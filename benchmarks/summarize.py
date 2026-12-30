# SPDX-License-Identifier: Apache-2.0
"""Compute the published single-item differences and decoder length profiles."""

from collections import Counter
from pathlib import Path
import json
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def main():
    outputs = read("observations.json")["outputs"]
    if len(outputs) != 288 or not all(x["style"] in {"O7", "S7"} for x in outputs):
        raise ValueError("Unexpected calibration layout")
    print("Calibration records:", len(outputs))
    print("Configuration / mean generated tokens over 16 families and two conditions")
    for arm in "BCDEFGHI":
        batch = [x for x in outputs if x["style"] == "O7" and x["arm"] == arm]
        expected = Counter((i, mode) for i in range(1, 17) for mode in ("p0", "p1"))
        if Counter((x["case"], x["version"]) for x in batch) != expected:
            raise ValueError("Mismatched case ids")
        print(arm, f"{mean(x['length'] for x in batch):.2f}")

    sample = read("followup.json")
    print("E4 total:", sample["calibration"] + sample["confirmation"])
    n = sample["families"] * sample["conditions"] * sample["settings_per_side"]
    if n != 512 or set(sample["comparisons"]) != {"T", "R"}:
        raise ValueError("Unexpected comparison design")
    print(f"Single-item differences, {sample['families']} families, {n} responses per side")
    for flag, row in sample["comparisons"].items():
        for what in ("additional_hits", "additional_stated"):
            count = row[what]
            if type(count) is not int or abs(count) > n:
                raise ValueError("Invalid aggregate count")
            print(flag, row["field"], what, f"{count:+d}", f"{100 * count / n:+.2f} pp")


if __name__ == "__main__":
    main()
