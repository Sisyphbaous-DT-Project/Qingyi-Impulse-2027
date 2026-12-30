# SPDX-License-Identifier: Apache-2.0
"""固定位置增量和两套独立 KV。原生模型层与 generate/forward 不被改写。"""

from dataclasses import dataclass

import torch
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask


@dataclass(frozen=True)
class Variant:
    thinking: bool = False
    memory: bool = False
    repeat: bool = False

    @property
    def layers(self):
        return 32 if self.repeat else 28


class History:
    def __init__(self, model, variant):
        self.main = DynamicCache(config=model.config)
        self.cycle = DynamicCache(config=model.config) if variant.repeat else None
        self.variant = variant
        self.steps = 0
        self.n = 0
        self.once = 0

    def check(self, width, batch):
        ptr = set()
        for cache, indices in ((self.main, range(28)), (self.cycle, range(14, 18))):
            if cache is None:
                continue
            for j in indices:
                layer = cache.layers[j]
                assert layer.get_seq_length() == width and layer.keys.shape == layer.values.shape
                assert layer.keys.shape[0] == batch
                for t in (layer.keys, layer.values):
                    address = t.data_ptr()
                    assert address not in ptr
                    ptr.add(address)
        if self.cycle is not None:
            assert not any(self.cycle.get_seq_length(i) for i in (*range(14), *range(18, 28)))
        return len(ptr) // 2


def position(mask, n):
    return (mask.long().cumsum(-1) - 1).clamp_min(0)[:, -n:]


@torch.inference_mode()
def forward_tokens(model, ids, mask, variant, history=None, anchor=None, delta=None, diagnostic=False):
    """ids 仅含当前块；mask 含全部前缀。anchor 是左填充后的绝对列，只允许预填阶段使用。"""
    body = model.model
    if len(body.layers) != 28 or body.has_sliding_layers:
        raise ValueError("Requires the 28-layer full-attention checkpoint")
    bs, n = ids.shape
    past = history.main if history is not None else None
    seen = past.get_seq_length() if past is not None else 0
    if history is not None:
        assert seen == history.n and history.variant == variant
        assert (not variant.repeat) or history.cycle.get_seq_length(14) == seen
    if mask.shape != (bs, seen + n) or n < 1:
        raise ValueError("inconsistent append")
    # 在第一层更新之前构造共享位置和掩码。第二遍没有增加序列长度。
    pos = position(mask, n)
    z = body.embed_tokens(ids)
    if delta is not None:
        if seen or not variant.memory or anchor is None:
            raise ValueError("only the original anchor may be injected")
        if delta.shape != (bs, z.size(-1)) or anchor.shape != (bs,):
            raise ValueError("invalid write shape")
        rows = torch.arange(bs, device=z.device)
        if not bool(((anchor >= 0) & (anchor < n)).all()) or not bool(mask[rows, anchor].all()):
            raise ValueError("anchor in padding")
        if not bool(torch.isfinite(delta).all()):
            raise ValueError("non-finite bridge")
        z = z.clone()
        z[rows, anchor] = (z[rows, anchor].float() + delta.float()).to(z.dtype)
        if history is not None:
            history.once += 1
    elif variant.memory and seen == 0:
        raise ValueError("missing prior memory")
    elif anchor is not None:
        raise ValueError("unexpected anchor")
    mask4 = create_causal_mask(
        config=body.config, inputs_embeds=z, attention_mask=mask, past_key_values=past, position_ids=pos
    )
    rope = body.rotary_emb(z, pos)

    def block(h, lo, hi, kv):
        for j in range(lo, hi):
            h = body.layers[j](
                h,
                attention_mask=mask4,
                position_ids=pos,
                position_embeddings=rope,
                use_cache=kv is not None,
                past_key_values=kv,
            )
        return h

    z = block(z, 0, 14, past)
    if variant.repeat:
        for t in range(2):
            kv = past if t == 0 else (history.cycle if history is not None else None)
            out = block(z, 14, 18, kv)
            z = (z.float() + 0.5 * (out.float() - z.float())).to(z.dtype)
    else:
        z = block(z, 14, 18, past)
    z = body.norm(block(z, 18, 28, past))
    logits = model.lm_head(z[:, -1:, :])[:, 0, :].float()
    if history is not None:
        history.steps += 1
        history.n = seen + n
        if diagnostic:
            assert history.check(seen + n, bs) == variant.layers
            assert history.once == int(variant.memory)
    return logits
