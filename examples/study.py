# SPDX-License-Identifier: Apache-2.0
"""Replay a 07C example with the Python standard library. No network, no model."""

from argparse import ArgumentParser
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qingyi_impulse import StudyController, demo_archive  # noqa: E402


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["p1", "p0", "closed", "missing", "clash", "stale"], default="p1")
    p.add_argument(
        "--use",
        choices=["now", "later", "private"],
        default="later",
        help="Simulated use profile, not permission to send",
    )
    p.add_argument(
        "--revoke", action="store_true", help="Revoke the measuring record before simulated delivery"
    )
    p.add_argument("--miss-window", action="store_true")
    args = p.parse_args()
    archive = demo_archive(args.mode)
    index = archive["index"]
    revisions = {doc["handle"]: doc["version"] for doc in index["directory"]}

    def read(handle, version):
        if revisions.get(handle) != version:
            raise PermissionError(handle)
        return archive["pages"][handle]

    print("Qingyi-Impulse-2027  /  07C  /  offline")
    print("Last chat:", index["sessions"][-1]["text"])
    output = StudyController().run(index, read, revisions)
    for event in output.trace:
        print(
            f"{event['spent'] / 100:4.2f}   {event['action']:<10} {event.get('title', event.get('reason', ''))}"
        )
    if not output.packet:
        return
    result = output.restore(revisions)
    claim = result["claim"]
    print(f"Estimate {claim['initial']:+d} s | overlap {claim['deduct']} s | net {claim['D']:+d} s")
    print(claim["claim"], claim["falsifier"])
    purpose = ["now", "later", "private"].index(args.use)
    plan = output.simulate(revisions, use=purpose)
    if args.revoke:
        revisions.pop(result["refs"][1][0])
    print(
        "Offline decision:",
        plan["action"],
        "->",
        output.resolve(plan, revisions, arrived=not args.miss_window),
    )


if __name__ == "__main__":
    main()
