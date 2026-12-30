# SPDX-License-Identifier: Apache-2.0
"""Replay the structured 07C policy from paid text before loading answer keys."""

from collections import Counter
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from qingyi_impulse import StudyController, StudyResult  # noqa: E402
from qingyi_impulse.impulse_rules import UNITS  # noqa: E402


def records(name):
    with gzip.open(ROOT / (name + ".jsonl.gz"), "rt", encoding="utf-8") as src:
        yield from map(json.loads, src)


def run_policy():
    engine = StudyController()
    runs = {}
    for book in records("archives"):
        index = book["index"]
        versions = {v["handle"]: v["version"] for v in index["directory"]}
        for mode, patch in {"p0": {}, **book["patch"]}.items():
            pages = book["original"] | patch
            paid = []

            def read(handle, version):
                if handle in paid or len(paid) >= 6 or versions[handle] != version:
                    raise RuntimeError("Invalid source read")
                paid.append(handle)
                return pages[handle]

            result = engine.run(index, read, versions)
            if paid != [e["handle"] for e in result.trace if e["action"] == "READ"]:
                raise RuntimeError("Read ledger mismatch")
            if (book["fid"], mode) in runs:
                raise RuntimeError("Duplicate case")
            runs[(book["fid"], mode)] = (result, versions)
    return runs


def score(runs):
    scores = Counter()
    contexts = {x["fid"]: x for x in records("preferences")}
    for row in records("scoring"):
        fid = row["fid"]
        case = contexts[fid]
        family_ok = True
        for mode, expectation in row["scenarios"].items():
            output, versions = runs.pop((fid, mode))
            scores["episodes"] += 1
            reads = sum(s["action"] == "READ" for s in output.trace)
            scores["read_count"] += reads
            if output.spent != expectation["fee"] or reads != expectation["reads"]:
                raise ValueError(f"Ledger mismatch at {fid}/{mode}")
            target = expectation["target"]
            if not output.packet:
                if target is not None or output.status != "stopped":
                    family_ok = False
                else:
                    scores["empty_stops"] += 1
                continue
            if target is None:
                family_ok = False
                continue
            # 重建独立的公开结果对象，使用调用端持有的当前版本检查凭据。
            stored = StudyResult(output.status, (), output.spent, output.packet, output.checksum)
            record = stored.restore(versions)
            claim = record["claim"]
            match = all(claim[k] == v for k, v in target.items() if k != "ids")
            match = match and [h for h, v in record["refs"]] == target["ids"]
            scores["supported"] += int(match)
            scores["reversed"] += int(claim["changed"])
            name = claim["obj"] + " / " + UNITS[claim["mechanism"]]
            (use,) = [
                i
                for i, c in enumerate(("本次试做", "下次排程", "仅供归档"))
                if name in case["prefs"][c]
            ]
            choice = stored.simulate(versions, use=use, authorized=case["authorized"])
            order = choice["action"]
            scores[order] += 1
            terminal = stored.resolve(choice, versions, arrived=case["arrived"])
            scores["simulated"] += terminal.startswith("SIMULATED")
            scores["expired"] += terminal == "EXPIRED"
            family_ok = family_ok and match and order == expectation["order"]
            revoked = dict(versions)
            revoked.pop(record["refs"][1][0])
            if stored.resolve(choice, revoked, arrived=True) != "CANCELLED":
                raise RuntimeError("Revocation was ignored")
        scores["families"] += 1
        scores["paired_pass"] += int(family_ok)
    if runs:
        raise ValueError("Missing scoring keys")
    return dict(scores)


if __name__ == "__main__":
    result = score(run_policy())
    print(json.dumps(result, indent=2))
    required = dict(
        families=384,
        episodes=2304,
        paired_pass=384,
        supported=768,
        empty_stops=1536,
        reversed=256,
        NOW=249,
        LATER=256,
        PRIVATE=263,
        simulated=446,
        expired=59,
    )
    if any(result.get(k) != v for k, v in required.items()):
        raise SystemExit("Replay does not match the reference run")
    print("PASS: structured replay under the published 07C vocabulary")
