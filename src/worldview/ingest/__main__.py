"""Локальный CLI загрузки источника."""

import argparse
import sys

from . import ingest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Локальный импорт проверенного источника в staging")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        ingest(args.manifest, args.out)
    except (ValueError, OSError, ImportError) as exc:
        print(f"Ошибка импорта: {exc}", file=sys.stderr)
        return 1
    print("Импорт завершён")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
