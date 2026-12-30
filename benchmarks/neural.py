# SPDX-License-Identifier: Apache-2.0
"""Reproduce the two address-conditioned memory vectors in the offline figure."""

import argparse
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main(path):
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    m = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype="auto", trust_remote_code=True
    ).eval()
    m.check_impulse()
    session = m.new_session("two-card-demo", {"x": 1, "y": 1})
    demo = json.loads(Path(__file__).with_name("observations.json").read_text(encoding="utf-8"))
    m.observe_text(session, tok, "x", 1, "甲档：需要复查。")
    m.observe_text(session, tok, "y", 1, "乙档：不用复查。")
    snapshot = m.snapshot(session)
    addresses = "公开名片：“青禾”对应“甲档”，“白鹭”对应“乙档”。\n问题：“{}”"
    results = []
    for name, reference in zip(("青禾", "白鹭"), demo["query"], strict=True):
        view = m.read_memory(session, tok, addresses.format(name))
        if reference["alias"] != name or tuple(view.delta.shape) != (1, 1024):
            raise ValueError("Unexpected address or projection shape")
        torch.testing.assert_close(
            view.final[0], torch.tensor(reference["vector"]), rtol=1e-4, atol=2e-6
        )
        results.append(view.final[0])
        print(name, "| read", view.final.shape[-1], "| write", view.delta.shape[-1])
    if torch.equal(*results) or m.snapshot(session) != snapshot:
        raise ValueError("Expected two unique views of one unchanged history")
    print("PASS: two distinct queries, one unchanged memory state")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    main(parser.parse_args().path.resolve(strict=True))
