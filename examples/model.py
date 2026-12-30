# SPDX-License-Identifier: Apache-2.0
"""Use the full local checkpoint with either the installed code or the packaged HF code."""

import argparse
from pathlib import Path
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, help="Directory containing model.safetensors and config.json")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--memory", action="store_true", help="Add a demo history and inject its selected vector"
    )
    p.add_argument("--repeat", action="store_true", help="Use two passes through layers 15 to 18")
    p.add_argument("--thinking", action="store_true", help="Enable the Qwen3 thinking template")
    p.add_argument(
        "--local-code", action="store_true", help="Use this GitHub checkout instead of dynamic HF code"
    )
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--limit", type=int, default=None, help="Optional token budget, including reasoning tokens"
    )
    p.add_argument("--prompt")
    args = p.parse_args()
    root = args.path.resolve(strict=True)
    if not root.is_dir():
        p.error("Pass the model directory")
    if args.device == "cpu":
        torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    if args.local_code:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from qingyi_impulse import QingyiImpulseForCausalLM

        model = QingyiImpulseForCausalLM.from_pretrained(root, dtype="auto", local_files_only=True)
    else:
        # 仅加载已审阅且通过校验的本地发布目录。
        model = AutoModelForCausalLM.from_pretrained(
            root, trust_remote_code=True, dtype="auto", local_files_only=True
        )
    model.to(args.device).eval()
    model.check_impulse()
    session = None
    address = None
    if args.memory:
        session = model.new_session("example", {"x": 1, "y": 1})
        for key, s in [("x", "甲档：需要复查。"), ("y", "乙档：不用复查。")]:
            model.observe_text(session, tok, key, 1, s)
        address = "公开名片：“青禾”对应“甲档”，“白鹭”对应“乙档”。\n问题：“青禾”"
        print("Selective score:", round(model.memory_score(session, tok, address), 4))
    prompt = args.prompt or (
        "青禾需要复查吗？只回答是或否。" if args.memory else "只用一句话解释什么是时间。"
    )
    result = model.generate_impulse(
        tok,
        [{"role": "user", "content": prompt}],
        session=session,
        public=address,
        memory=args.memory,
        repeat=args.repeat,
        thinking=args.thinking,
        seed=args.seed,
        max_new_tokens=args.limit,
    )
    print(result.text)
    print(
        f"finish={result.reason}, complete={result.complete}, tokens={result.generated_tokens}, "
        f"thinking={result.thinking_tokens}, writes={result.memory_writes}, layers={result.logical_layers}"
    )
    archive = model.demo_archive()
    live = {d["handle"]: d["version"] for d in archive["index"]["directory"]}
    case = model.study_controller().run(
        archive["index"], lambda handle, version: archive["pages"][handle], live
    )
    print("07C retained example:", case.restore(live)["claim"]["claim"])
    print("Readout diagnostics:", model.inspect_study(tok, case, live))


if __name__ == "__main__":
    main()
