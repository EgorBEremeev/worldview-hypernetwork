"""Операционная проверка документов контракта 1.0."""

import argparse
import sys

from . import load_document, validate_manifest, validate_protocol, validate_registry


def main(argv=None):
    parser = argparse.ArgumentParser(description="Проверка реестра, протокола и манифеста")
    parser.add_argument("--registry", required=True, help="канонический YAML-реестр")
    parser.add_argument("--protocol", help="YAML/JSON протокола")
    parser.add_argument("--manifest", help="YAML/JSON завершённого прогона; требует --protocol")
    args = parser.parse_args(argv)
    if args.manifest and not args.protocol:
        parser.error("--manifest требует --protocol")
    try:
        registry = load_document(args.registry)
        validate_registry(registry)
        if args.protocol:
            protocol = load_document(args.protocol)
            validate_protocol(protocol, registry)
            if args.manifest:
                validate_manifest(load_document(args.manifest), protocol)
    except ValueError as exc:
        print(f"Ошибка проверки: {exc}", file=sys.stderr)
        return 1
    print("Проверка пройдена")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
