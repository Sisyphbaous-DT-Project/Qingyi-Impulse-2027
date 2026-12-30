# SPDX-License-Identifier: Apache-2.0
"""Generate one exposed case. Scoring references are loaded only after inference."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qingyi_impulse import QingyiImpulseForCausalLM  # noqa: E402

FLAGS = dict(B="000", C="100", D="010", E="011", F="001", G="110", H="101", I="111")


def find(filename, case):
    with Path(__file__).with_name(filename).open(encoding="utf-8") as src:
        return next(row for row in map(json.loads, src) if row["id"] == case)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--case", type=int, choices=range(1, 17), default=1)
    parser.add_argument("--arm", choices=FLAGS, default="B")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--limit", type=int, default=None, help="Optional caller budget, e.g. 192")
    args = parser.parse_args()
    path = args.model.resolve(strict=True)
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = (
        QingyiImpulseForCausalLM.from_pretrained(
            path, local_files_only=True, dtype="auto", attn_implementation="sdpa"
        )
        .to(args.device)
        .eval()
    )
    task = find("generation.jsonl", args.case)
    q = task["request"]
    session = model.new_session("example", {"x": 1, "y": 1})
    for name, line in zip(("x", "y"), q["events"], strict=True):
        model.observe_text(session, tokenizer, name, 1, line)
    public = q["title"] + "\n问题：“" + q["alias"] + "”"
    conversation = [
        {"role": "system", "content": q["instruction"]},
        {"role": "user", "content": q["body"]},
    ]
    thinking, memory, repeat = [item == "1" for item in FLAGS[args.arm]]
    result = model.generate_impulse(
        tokenizer,
        conversation,
        session=session,
        public=public,
        memory=memory,
        repeat=repeat,
        thinking=thinking,
        seed=task["seed"],
        max_new_tokens=args.limit,
    )
    print("Output:", result.text)
    print(
        "Stop:",
        result.reason,
        "| complete:",
        result.complete,
        "| generated:",
        result.generated_tokens,
        "| thinking:",
        result.thinking_tokens,
        "| prompt:",
        result.prompt_tokens,
        "| layers:",
        result.logical_layers,
    )
    gold = find("references.jsonl", args.case)
    print("Independent reference:", json.dumps(gold, ensure_ascii=False))


if __name__ == "__main__":
    main()
