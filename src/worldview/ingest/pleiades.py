"""Исходная запись Place Pleiades и диагностика вложенных объектов."""

import json
import math
import re
from collections.abc import Iterator
from pathlib import Path


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"повтор ключа {key!r}")
        obj[key] = value
    return obj


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"неконечное число {value!r}")
    return parsed


def _nested_issues(place: dict, field: str) -> Iterator[dict[str, str]]:
    collection = place.get(field)
    if collection is None:
        return
    locator = f"$.{field}"
    if not isinstance(collection, list):
        yield {"record_locator": locator, "reason": "invalid_collection"}
        return
    for index, value in enumerate(collection):
        nested = f"{locator}[{index}]"
        if not isinstance(value, dict):
            yield {"record_locator": nested, "reason": "invalid_nested_object"}
            continue
        child_id = value.get("id")
        if not isinstance(child_id, str) or not child_id.strip():
            yield {"record_locator": f"{nested}.id", "reason": "invalid_nested_id"}
        attestations = value.get("attestations")
        if attestations is None:
            continue
        if not isinstance(attestations, list):
            yield {"record_locator": f"{nested}.attestations", "reason": "invalid_attestations"}
            continue
        for position, attestation in enumerate(attestations):
            if not isinstance(attestation, dict):
                yield {
                    "record_locator": f"{nested}.attestations[{position}]",
                    "reason": "invalid_attestation",
                }


def parse(path: Path) -> tuple[list[dict], list[dict]]:
    """Разобрать один канонический JSON Place, сохранив нативные поля и историю.

    Непригодный JSON или тип документа вызывает ValueError. Ошибка идентичности
    исключает запись. Нарушения структуры альтернатив получают адреса JSONPath.
    """
    try:
        place = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_float=_finite_float,
            parse_constant=_finite_float,
        )
    except (OSError, ValueError, RecursionError) as error:
        raise ValueError(f"Pleiades {path}: невозможно прочитать исходный JSON: {error}") from error
    if not isinstance(place, dict) or place.get("@type") != "Place" or place.get("type") != "FeatureCollection":
        raise ValueError(f"Pleiades {path}: ожидается объект Place в представлении FeatureCollection")

    source_id = place.get("id")
    if not isinstance(source_id, str) or re.fullmatch(r"[1-9][0-9]*", source_id) is None:
        return [], [{"record_locator": "$.id", "reason": "invalid_place_id"}]
    canonical_path = f"pleiades.stoa.org/places/{source_id}"
    if place.get("uri") not in (f"https://{canonical_path}", f"http://{canonical_path}"):
        return [], [{"record_locator": "$.uri", "reason": "invalid_place_uri"}]

    issues = [issue for field in ("locations", "names") for issue in _nested_issues(place, field)]
    return [{"source_record_id": source_id, "record_locator": "$", "native": place}], issues
