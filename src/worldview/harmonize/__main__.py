"""Командная строка офлайн-гармонизации T05."""

import argparse
import sys

from . import harmonize


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("oracc", "pleiades", "crosswalk", "out"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    try:
        harmonize(args.oracc, args.pleiades, args.crosswalk, args.out)
    except (ValueError, OSError, ImportError) as exc:
        print(f"Гармонизация остановлена: {exc}", file=sys.stderr)
        return 1
    print("Гармонизация завершена")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
