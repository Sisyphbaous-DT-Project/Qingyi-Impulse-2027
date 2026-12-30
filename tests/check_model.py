# SPDX-License-Identifier: Apache-2.0
"""Offline verification of a full, already reviewed HF directory. CPU only."""

import argparse
import os
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def rejected(kind, func, *args):
    try:
        func(*args)
    except kind:
        return
    raise AssertionError("Expected an exception: " + kind.__name__)


@torch.inference_mode()
def main(root):
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    m, info = AutoModelForCausalLM.from_pretrained(
        root,
        local_files_only=True,
        trust_remote_code=True,
        dtype="auto",
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    m.eval()
    assert not any(info.values()), info
    assert m.check_impulse()
    assert m.device.type == "cpu"
    assert m.embedding.weight.dtype == torch.bfloat16
    assert sum(t.numel() for t in m.parameters()) == 596412162
    assert all(p.dtype == torch.float32 for p in m.memory.parameters())
    print("PASS full model, one tied embedding, no missing keys")
    question = [{"role": "user", "content": "二加三等于几？只写数字。"}]
    raw = tok.apply_chat_template(
        question, add_generation_prompt=True, enable_thinking=False, tokenize=False
    )
    baseline = tok(raw, return_tensors="pt", add_special_tokens=False)
    native = m.generate(
        **baseline,
        max_new_tokens=12,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=151643,
        eos_token_id=[151645, 151643],
    )
    ids = native[0, baseline["input_ids"].shape[1] :].tolist()
    expected = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
    result = m.generate_impulse(tok, question, temperature=0, max_new_tokens=12)
    assert expected == result.text and len(ids) == result.generated_tokens
    s = m.new_session("unit", {"a": 1, "b": 1}, credit=16)
    for k, text in [("a", "甲档：需要复查。"), ("b", "乙档：不用复查。")]:
        m.observe_text(s, tok, k, 1, text)
    snap = m.snapshot(s)
    m.observe_text(s, tok, "b", 1, "乙档：不用复查。")
    assert s.left == 14
    address = "本轮名片：“青禾”对应“甲档”，“白鹭”对应“乙档”。\n问题：“{}”"
    assert m.memory_score(s, tok, address.format("青禾")) > 0
    assert m.memory_score(s, tok, address.format("白鹭")) < 0
    assert m.snapshot(s) == snap
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "snapshot.json"
        snap.save(path)
        rejected(FileExistsError, snap.save, path)
        m.restore(s, m.load_snapshot(path))
        assert s.left == 12
    for memory in [False, True]:
        for repeat in [False, True]:
            for thinking in [False, True]:
                item = m.generate_impulse(
                    tok,
                    question,
                    session=s,
                    public=address.format("青禾"),
                    memory=memory,
                    thinking=thinking,
                    repeat=repeat,
                    max_new_tokens=3,
                )
                assert item.logical_layers == 28 + 4 * repeat and item.memory_writes == int(memory)
                assert "<think" not in item.text and "</think" not in item.text
                assert 0 < item.generated_tokens <= 3
    m.revise(s, {"a": None})
    rejected(PermissionError, m.restore, s, snap)
    assert s.left == 11
    s.cancel()
    rejected(PermissionError, m.read_state, s)
    print("PASS native greedy equivalence, eight paths, two aliases, snapshot and revocation")
    demo = m.demo_archive()
    live = {i["handle"]: i["version"] for i in demo["index"]["directory"]}
    result = m.study_controller().run(demo["index"], lambda h, v: demo["pages"][h], live)
    assert result.restore(live)["claim"]["D"] == -3
    assert m.inspect_study(tok, result, live)["explicit"] == 0
    assert not torch.cuda.is_initialized()
    print("PASS offline study and frozen neural readout")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    main(cli.parse_args().model.resolve(strict=True))
