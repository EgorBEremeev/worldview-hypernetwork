"""Локальный запуск проверок E02."""

import argparse
import json
import sys
from pathlib import Path

from .published import published_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("published", help="проверить опорные значения Капицы")
    compare = commands.add_parser("compare", help="сравнить кривые на версионированном ряде")
    compare.add_argument("--series", required=True, type=Path)
    compare.add_argument("--source-manifest", required=True, type=Path)
    compare.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "published":
        print(json.dumps(published_result(), ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    from .runner import run

    try:
        target = run(args.series, args.source_manifest, args.out)
    except (OSError, ValueError) as error:
        print(f"E02: {error}", file=sys.stderr)
        return 1
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
