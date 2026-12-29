#!/usr/bin/env python3
"""Verify the immutable research program and registry against original bytes.

No third-party dependencies. This verifies integrity, not scientific validity.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/program/baseline-manifest.json"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify() -> list[str]:
    errors: list[str] = []
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    by_name = {item["path"]: item for item in manifest["artifacts"]}
    expected = {
        "docs/program/worldview-hypernetwork-research-program-v1.0.md",
        "docs/program/worldview-hypernetwork-data-experiments-v1.0.md",
        "docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml",
    }
    if set(by_name) != expected or len(manifest["artifacts"]) != len(expected):
        errors.append("Unexpected or duplicate baseline-manifest entries")
    for path in sorted(expected):
        entry = by_name.get(path)
        p = ROOT / path
        if entry is None or not p.is_file():
            errors.append(f"Missing baseline: {path}")
            continue
        data = p.read_bytes()
        if sha256(data) != entry["sha256"] or len(data) != entry["size_bytes"]:
            errors.append(f"Baseline differs: {path}")
        else:
            print(f"OK baseline {path}  {len(data)} B")
    return errors


def main() -> int:
    try:
        errors = verify()
    except (OSError, ValueError, KeyError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    if errors:
        print("\n".join(f"FAIL: {e}" for e in errors), file=sys.stderr)
        return 1
    print("PASS: Research program documents match the baseline manifest.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
