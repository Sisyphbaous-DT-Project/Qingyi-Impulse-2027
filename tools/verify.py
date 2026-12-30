# SPDX-License-Identifier: Apache-2.0
"""Check a release directory against its bundled SHA-256 list, without importing model code."""

import argparse
from hashlib import sha256
from pathlib import Path, PurePosixPath
import re


def checksum(path):
    result = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def verify(root):
    root = root.resolve(strict=True)
    manifest = root / "SHA256SUMS"
    seen = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, sep, raw = line.partition("  ")
        path = PurePosixPath(raw)
        if (
            not re.fullmatch("[0-9a-f]{64}", expected)
            or not sep
            or not raw
            or path.is_absolute()
            or ".." in path.parts
            or "\\" in raw
            or ":" in raw
            or path in seen
        ):
            raise ValueError("Invalid entry in SHA256SUMS")
        seen.add(path)
        p = root.joinpath(*path.parts)
        if not p.is_file() or not p.resolve().is_relative_to(root) or checksum(p) != expected:
            raise SystemExit("Missing or changed: " + raw)
    if not seen:
        raise SystemExit("No entries in SHA256SUMS")
    print(f"PASS: {len(seen)} files matched SHA256SUMS")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=here if (here / "SHA256SUMS").exists() else here.parent,
    )
    verify(parser.parse_args().directory)
