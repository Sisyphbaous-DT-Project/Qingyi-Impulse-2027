# SPDX-License-Identifier: Apache-2.0
"""Qingyi-Impulse-2027. Ordinary Qwen3 generation and opt-in research paths."""

import math
import random
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn
from transformers import Qwen3ForCausalLM

from .impulse_decoder import History, Variant, forward_tokens
from .impulse_example import demo_archive
from .impulse_memory import EventMemory, SelectiveMemoryRead, Unavailable
from .impulse_rules import values
from .impulse_state import Event, Session, Snapshot, StateAPI
from .impulse_study import StudyController


@dataclass(frozen=True)
class ImpulseAnswer:
    """Final text and accounting. Unclosed private reasoning is never returned."""

    text: str
    reason: str
    complete: bool
    prompt_tokens: int
    generated_tokens: int
    thinking_tokens: int
    memory_writes: int
    logical_layers: int


def _sample(logits, rng, temperature, top_p, top_k):
    if not torch.isfinite(logits).all():
        raise ArithmeticError("nonfinite logits")
    if temperature == 0:
        return int(logits.argmax())
    values, ids = torch.topk(logits, top_k, sorted=True)
    weights = torch.softmax(values.float() / temperature, dim=-1)
    before = torch.cat((weights[:1] * 0, weights[:-1].cumsum(0)))
    cdf = weights.masked_fill(before >= top_p, 0).cumsum(0)
    selected = (cdf <= rng.random() * cdf[-1]).sum().clamp_max(top_k - 1)
    return int(ids[selected])


def _final(tok, ids, thinking, reason, prompt, writes, layers):
    raw = ids[:-1] if reason == "eos" else ids
    split = 0
    if thinking:
        closing = [j for j, t in enumerate(raw) if t == 151668]
        opening = [j for j, t in enumerate(raw) if t == 151667]
        if len(closing) != 1 or len(opening) > 1 or (opening and opening[0] > closing[0]):
            return ImpulseAnswer(
                "",
                "unclosed" if reason == "eos" else reason,
                False,
                prompt,
                len(ids),
                len(raw),
                writes,
                layers,
            )
        split = closing[0] + 1
    if any(t in (151667, 151668) for t in raw[split:]):
        return ImpulseAnswer("", "bad_tags", False, prompt, len(ids), split, writes, layers)
    text = tok.decode(
        raw[split:], skip_special_tokens=False, clean_up_tokenization_spaces=False
    ).strip()
    if "<think" in text or "</think" in text:
        return ImpulseAnswer("", "bad_tags", False, prompt, len(ids), split, writes, layers)
    return ImpulseAnswer(
        text, reason, bool(reason == "eos" and text), prompt, len(ids), split, writes, layers
    )


class QingyiImpulseForCausalLM(StateAPI, Qwen3ForCausalLM):
    """Qwen3 chat with the frozen 06B reader and the 07C shared-depth decoder."""

    _keep_in_fp32_modules_strict = {"memory", "reader", "write_out"}

    def __init__(self, config):
        opts = getattr(config, "impulse", None)
        if not opts or (config.hidden_size, config.num_hidden_layers, config.tie_word_embeddings) != (
            1024,
            28,
            True,
        ):
            raise ValueError("Expected a full Qingyi-Impulse-2027 checkpoint.")
        super().__init__(config)
        self.settings = SimpleNamespace(**opts)
        if (self.settings.first, self.settings.stop, self.settings.alpha, self.settings.hidden) != (
            14,
            18,
            0.5,
            128,
        ):
            raise ValueError("Unsupported recurrent layout")
        self.memory = EventMemory(1024, 128).float()
        self.reader = SelectiveMemoryRead()
        self.write_out = nn.Linear(128, 1024, bias=False, dtype=torch.float32)
        self.post_init()
        self.eval()

    @property
    def embedding(self):
        return self.get_input_embeddings()

    def check_impulse(self):
        """Check the public checkpoint's structure after loading on a single device."""
        device = self.embedding.weight.device
        if device.type == "meta" or self.embedding.weight.data_ptr() != self.lm_head.weight.data_ptr():
            raise ValueError("Load the full tied model on one device")
        for module in (self.memory, self.write_out, self.reader):
            for t in (*module.parameters(), *module.buffers()):
                if t.device != device or t.dtype != torch.float32:
                    raise ValueError("Use dtype='auto' at load and .to(device) without a dtype")
        self.reader.check_basis()
        return True

    def new_session(self, session_id, versions, credit=256):
        self.check_impulse()
        return Session(session_id, versions, credit)

    def load_snapshot(self, path):
        return Snapshot.load(path)

    def observe_text(self, session, tokenizer, source, version, text, depends=()):
        tokens = tokenizer.encode(text, add_special_tokens=False)
        return self.observe(session, Event(source, version, tokens, depends))

    @torch.inference_mode()
    def read_memory(self, session, tokenizer, public, mode="selective"):
        """Compute one temporary, query-specific delta without changing session state."""
        with session.lock:
            session.check()
            if len(session.events) != 2:
                raise Unavailable("The 06B reader expects two authorized records")
            return self.reader.read_memory(
                self.read_state(session), public, tokenizer, self.embedding, self.write_out, mode
            )

    @torch.inference_mode()
    def memory_score(self, session, tokenizer, public):
        """Return the 07 scalar score before the language model. Zero is a tie."""
        result = self.read_memory(session, tokenizer, public)
        coeff = result.raw_unit @ self.reader.pinv.T
        return float(coeff[0, 1] + result.address.eta[0] * coeff[0, 2])

    @torch.inference_mode()
    def generate_impulse(
        self,
        tokenizer,
        messages,
        *,
        session=None,
        public=None,
        memory=False,
        repeat=False,
        thinking=False,
        seed=0,
        max_new_tokens=None,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
    ):
        """Generate one final response. All history and sampling state are request-local.

        A session and address supply the optional historical context on both sides
        of a paired comparison. Set memory=True to additionally inject its vector.
        By default generation ends at EOS or the model's native context boundary.
        """
        if self.training:
            raise ValueError("Use eval() for inference")
        if (
            not math.isfinite(temperature)
            or temperature < 0
            or not 0 < top_p <= 1
            or not 1 <= top_k <= self.config.vocab_size
        ):
            raise ValueError("invalid sampling settings")
        if max_new_tokens is not None and (type(max_new_tokens) is not int or max_new_tokens < 1):
            raise ValueError("max_new_tokens must be a positive integer or None")
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("End messages with a user request")
        messages = [dict(m) for m in messages]
        delta = anchor = marker = signed = None
        if session is None:
            if public is not None or memory:
                raise ValueError("Memory needs a session and public address")
        else:
            if not public:
                raise ValueError("Missing public address")
            with session.lock:
                read = self.read_memory(session, tokenizer, public)
                if memory:
                    delta = read.delta
                signed = session.events
                header, question = public.split("\n问题：")
                who = question.split("“", 1)[1].split("”", 1)[0]
                marker = "本次采用“" + who + "”的记录。"
                records = " ".join(
                    tokenizer.decode(
                        list(e.tokens), skip_special_tokens=False, clean_up_tokenization_spaces=False
                    )
                    for e in signed
                )
                messages[-1]["content"] = (
                    "旧工况记录\n"
                    + header
                    + "\n"
                    + records
                    + "\n"
                    + marker
                    + "\n"
                    + messages[-1]["content"]
                )
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
        enc = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=memory)
        device = self.embedding.weight.device
        if memory:
            if prompt.count(marker) != 1:
                raise ValueError("Ambiguous historical anchor")
            offset = prompt.index(marker) + len(marker) - 1
            j = next(i for i, (lo, hi) in enumerate(enc["offset_mapping"]) if lo <= offset < hi)
            anchor = torch.tensor([j], device=device)
        ids = torch.tensor([enc["input_ids"]], device=device)
        p = ids.shape[1]
        space = self.config.max_position_embeddings - p
        if space <= 0:
            raise ValueError("No space left in the context window")
        n = space if max_new_tokens is None else min(space, max_new_tokens)
        v = Variant(thinking, memory, repeat)
        cache = History(self, v)
        mask = torch.ones_like(ids)
        out = []
        reason = "context" if n == space else "limit"
        rng = random.Random(seed)

        def check_session():
            if session is not None:
                with session.lock:
                    session.check()
                    if session.events != signed:
                        raise PermissionError("History changed during generation")

        for k in range(n):
            check_session()
            logits = forward_tokens(
                self, ids, mask, v, cache, anchor if not k else None, delta if not k else None
            )
            token = _sample(logits[0], rng, temperature, top_p, top_k)
            out.append(token)
            if token in (151645, 151643):
                reason = "eos"
                break
            ids = torch.tensor([[token]], device=device)
            mask = torch.cat((mask, mask[:, -1:]), 1)
        check_session()
        return _final(tokenizer, out, thinking, reason, p, cache.once, v.layers)

    @staticmethod
    def study_controller():
        """The local structured planner, independent of the language model."""
        return StudyController()

    @staticmethod
    def demo_archive(mode="p1"):
        return demo_archive(mode)

    @staticmethod
    def communication_values(reliability, use, probability=0.8):
        return values(reliability, use, probability)[0]

    @torch.inference_mode()
    def probe_memory(self, session, tokenizer, public):
        """07C research diagnostic only. Never used as a permission or as a fact."""
        address = self.read_memory(session, tokenizer, public)
        state = address.raw_unit[0].double().cpu()
        unit = state / torch.linalg.vector_norm(state).clamp_min(1e-8)
        eta = float(address.address.eta.item())
        vector = torch.cat([unit, unit * eta, torch.tensor([eta, 1.0], dtype=torch.float64)])
        weights = torch.tensor(self.settings.linear_probe, dtype=torch.float64)
        return float(vector @ weights)

    def inspect_study(self, tokenizer, result, live):
        """Run the frozen neural readouts on a retained, still authorized study."""
        entry = result.restore(live)
        page = entry["facts"]["archive"]
        sess = self.new_session("local-diagnostic", {"first": 1, "second": 1}, credit=2)
        for key, body in zip(("first", "second"), page["events"], strict=True):
            self.observe_text(sess, tokenizer, key, 1, body)
        address = page["title"] + "\n问题：“" + page["alias"] + "”"
        try:
            selective = self.memory_score(sess, tokenizer, address)
            ridge = self.probe_memory(sess, tokenizer, address)
            result.restore(live)
            return {"selective": selective, "ridge": ridge, "explicit": entry["claim"]["u"]}
        finally:
            sess.cancel()
