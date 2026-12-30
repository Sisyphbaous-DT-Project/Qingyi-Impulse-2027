# SPDX-License-Identifier: Apache-2.0
"""逐词、逐事件共享 GRU。输入仅为按可见顺序排列的 token 列表。"""

import re
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


class EventMemory(nn.Module):
    def __init__(self, width=1024, hidden=128):
        super().__init__()
        self.project = nn.Linear(width, hidden, bias=False)
        self.cell = nn.GRUCell(hidden + 2, hidden)
        self.aux = nn.Linear(hidden, 2)
        self.hidden = hidden

    def advance(self, value, state, tag):
        flags = value.new_tensor(tag).expand(len(value), 2)
        return self.cell(torch.cat((value, flags), dim=-1), state)

    def encode(self, embedding, seqs, title=False):
        if not seqs or any(not w for w in seqs):
            raise ValueError("empty event")
        device = self.project.weight.device
        length = torch.tensor(list(map(len, seqs)), device=device)
        n = max(map(len, seqs))
        ids = torch.tensor(
            [list(w) + [0] * (n - len(w)) for w in seqs], device=device, dtype=torch.long
        )
        x = self.project(embedding(ids).to(self.project.weight.dtype))
        h = x.new_zeros(len(seqs), self.hidden)
        for j, item in enumerate(x.unbind(dim=1)):
            updated = self.advance(item, h, (0, 0) if title else (0, 1))
            h = torch.where((j < length)[:, None], updated, h)
        return h

    def link(self, first, second):
        return self.advance(second, first, (1, 1))

    def forward(self, embedding, histories, trace=False):
        if not histories:
            raise ValueError("empty batch")
        u = self.project.weight.new_zeros((len(histories), self.hidden))
        sizes = list(map(len, histories))
        frames = [u]
        if sum(sizes):
            h = self.encode(embedding, [event for hist in histories for event in hist])
            batches = nn.utils.rnn.pad_sequence(h.split(sizes), batch_first=True)
            ends = torch.tensor(sizes, device=u.device)
            for i, item in enumerate(batches.unbind(1)):
                u = torch.where((i < ends)[:, None], self.advance(item, u, (1, 0)), u)
                frames.append(u)
        return (u, torch.stack(frames, dim=1)) if trace else u


def normalize(x):
    return F.normalize(x, p=2, dim=-1, eps=1e-8)


class Unavailable(ValueError):
    """缺少可用记忆或可辨别地址。调用者必须保留不可用状态。"""


@dataclass(frozen=True)
class Address:
    eta: torch.Tensor
    attention: torch.Tensor
    logits: torch.Tensor
    polarity: torch.Tensor
    cosine: torch.Tensor


@dataclass(frozen=True)
class Readout:
    address: Address
    raw_unit: torch.Tensor
    temporary: torch.Tensor
    final: torch.Tensor
    delta: torch.Tensor


def fields(public):
    """公开格式校验，不从任何名称产生正负槽编号。"""
    if not isinstance(public, str) or public.count("\n问题：") != 1:
        raise Unavailable("expected two public cards and a question")
    header, question = public.split("\n问题：")
    if "：" not in header:
        raise Unavailable("missing cards")
    links = header.split("：", 1)[1].removesuffix("。").split("，")
    if len(links) != 2:
        raise Unavailable("two cards required")
    flat = []
    anchors = []
    for link in links:
        hit = re.fullmatch(r"“([^“”\n]+)”(?:对应|代表|指的是|指代|等同于|也叫|即)“([^“”\n]+)”", link)
        if hit is None:
            raise Unavailable("not an unambiguous public mapping")
        pair = hit.groups()
        flat.extend(pair)
        # 每张名片含一个锚点。协议允许调整名片顺序，也允许对调同一张名片内的两个名称。
        candidates = [name for name in pair if name[:1] in ("甲", "乙")]
        if len(candidates) != 1:
            raise Unavailable("missing or ambiguous anchor")
        anchors.extend(candidates)
    match = re.match(r"^“([^“”\n]+)”", question)
    if (
        len(set(flat)) != 4
        or len({a[0] for a in anchors}) != 2
        or anchors[0][1:] != anchors[1][1:]
        or not match
    ):
        raise Unavailable("invalid address")
    if question.count("“") != 1 or question.count("”") != 1 or "\n" in question:
        raise Unavailable("provide just the public question, without an answer rule")
    return tuple(flat + [match[1]])


def tokens(tokenizer, name):
    ids = tokenizer.encode(name, add_special_tokens=False)
    pair = list(ids.ids) if hasattr(ids, "ids") else list(ids)
    if len(pair) != 2 or tokenizer.decode(pair, skip_special_tokens=False) != name:
        raise Unavailable("a name must encode independently to two reversible tokens")
    return pair


class SelectiveMemoryRead(nn.Module):
    """无梯度参数。只保存旧训练集得到的 B、B⁺、w。"""

    def __init__(self):
        super().__init__()
        # 真实值随完整权重加载。构造期间支持 Transformers 的 meta device。
        for name, shape in (("B", (128, 4)), ("pinv", (4, 128)), ("w", (2048,))):
            self.register_buffer(name, torch.zeros(*shape, dtype=torch.float32))

    def check_basis(self):
        if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in self.buffers()):
            raise ValueError("invalid reader precision or nonfinite basis")
        identity = torch.eye(4, device=self.B.device)
        if not torch.allclose(self.pinv @ self.B, identity, atol=3e-6, rtol=0):
            raise ValueError("missing or incompatible reader basis")
        if not self.w.any():
            raise ValueError("missing reader direction")

    def encode_address(self, public, tokenizer, embedding):
        if isinstance(public, str):
            public = [public]
        if not public:
            raise Unavailable("empty address batch")
        ids = [[tokens(tokenizer, name) for name in fields(text)] for text in public]
        x = embedding(torch.tensor(ids, dtype=torch.long, device=self.B.device)).float()
        v = normalize(x).flatten(-2) / (2.0**0.5)
        if v.shape[1:] != (5, 2048) or not (abs(v.norm(dim=-1) - 1) < 2e-6).all():
            raise Unavailable("unsupported name vector")
        return v

    def resolve_address(self, public, tokenizer, embedding):
        phi = self.encode_address(public, tokenizer, embedding)
        sim = (phi[:, :4] * phi[:, 4:5]).sum(-1).reshape(-1, 2, 2)
        # 此处只检查合法性，不使用 argmax 或字符串匹配选槽。
        if not ((abs(sim - 1) < 3e-6).sum((1, 2)) == 1).all():
            raise Unavailable("unknown or nonunique query name")
        logits = torch.logsumexp(16 * sim, -1)
        a = torch.tanh((logits[:, 0] - logits[:, 1]) * 0.5)
        D = normalize((phi[:, 0] + phi[:, 1]) - (phi[:, 2] + phi[:, 3]))
        polarity = (D * self.w).sum(-1)
        eta = a * torch.tanh(2 * polarity)
        if not torch.isfinite(eta).all() or (eta == 0).any():
            raise Unavailable("unresolved card direction")
        return Address(eta, a, logits, polarity, sim)

    def read_memory(self, state, public, tokenizer, embedding, write_out, mode="selective"):
        if (
            state.ndim != 2
            or state.shape[1] != 128
            or not torch.isfinite(state).all()
            or (state.norm(dim=-1) == 0).any()
        ):
            raise Unavailable("invalid state")
        if write_out.weight.dtype != torch.float32 or any(
            t.dtype != torch.float32 for t in self.buffers()
        ):
            raise TypeError("memory reader and bridge must remain FP32")
        address = self.resolve_address(public, tokenizer, embedding)
        if len(address.eta) != len(state):
            raise Unavailable("one public query per state")
        unit = normalize(state.detach().float())
        coeff = unit @ self.pinv.T
        mu, c, d, h = self.B.T
        eta = address.eta[:, None]
        if mode == "legacy":
            read = unit
        elif mode == "zero":
            read = torch.zeros_like(unit)
        elif mode == "scalar":
            # 独立对照 C。不作为选择性读出的中间步骤。
            sign = torch.sign(coeff[:, 1:2] + eta * coeff[:, 2:3])
            if (sign == 0).any():
                raise Unavailable("scalar tie")
            read = mu + h + c * sign
        elif mode in ("selective", "uniform", "swapped"):
            if mode == "uniform":
                eta = torch.zeros_like(eta)
            if mode == "swapped":
                eta = -eta
            read = unit + (coeff[:, 0:1] - coeff[:, 3:4]) * h + coeff[:, 2:3] * (eta * c - d)
        else:
            raise ValueError("unsupported read mode")
        final = read if mode == "legacy" else normalize(read)
        return Readout(address, unit, read, final, write_out(final))

    forward = read_memory
