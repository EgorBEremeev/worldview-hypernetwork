"""Версионированный список кандидатов ORACC provenience → Pleiades Place."""

from urllib.parse import urlsplit

from .space import _place_identity


def _text(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _https_uri(uri):
    if not _text(uri) or any(ord(char) <= 32 for char in uri):
        return False
    try:
        parsed = urlsplit(uri)
    except ValueError:
        return False
    return parsed.scheme == "https" and bool(parsed.netloc) and parsed.username is None


def _labels(value, field):
    if not isinstance(value, list) or not all(_text(label) for label in value):
        raise ValueError(f"Crosswalk: {field} должен быть списком точных строк")
    if len(set(value)) != len(value):
        raise ValueError(f"Crosswalk: повтор метки в {field}")
    return set(value)


def _candidate(row, places, label, seen):
    if not isinstance(row, dict):
        raise ValueError(f"Crosswalk {label!r}: ожидается объект кандидата")
    place_id = row.get("place_id")
    uri = row.get("place_uri")
    _place_identity(place_id, uri)
    if place_id in seen:
        raise ValueError(f"Crosswalk {label!r}: повтор кандидата Place {place_id}")
    seen.add(place_id)
    if place_id not in places or places[place_id]["uri"] != uri:
        raise ValueError(f"Crosswalk {label!r}: Place {place_id} и URI расходятся со снимком")
    basis = row.get("basis")
    sources = row.get("sources")
    if not _text(basis) or not isinstance(sources, list) or not sources or not all(map(_https_uri, sources)):
        raise ValueError(f"Crosswalk {label!r}, Place {place_id}: требуется основание и HTTPS-источники")
    if uri not in sources or len(set(sources)) != len(sources):
        raise ValueError(f"Crosswalk {label!r}, Place {place_id}: нужен URI Place среди уникальных источников")
    return {"place_id": place_id, "place_uri": uri, "basis": basis, "sources": sources.copy()}


def build_crosswalk(config: dict, places: dict[str, dict]) -> dict:
    """Проверить явные ссылки и построить индекс точных меток provenience."""
    if not isinstance(config, dict) or config.get("schema_version") != "1.0":
        raise ValueError("Crosswalk: ожидается схема 1.0")
    version = config.get("crosswalk_version")
    if not _text(version) or config.get("source_field") != "provenience":
        raise ValueError("Crosswalk: требуются версия и нативное поле provenience")
    if not isinstance(places, dict):
        raise ValueError("Crosswalk: ожидается индекс Place по ID")
    for key, place in places.items():
        if not isinstance(place, dict) or place.get("place_id") != key:
            raise ValueError(f"Crosswalk: нативный ID Place не совпадает с ключом {key!r}")
        _place_identity(key, place.get("uri"))

    unknown = _labels(config.get("unknown_labels"), "unknown_labels")
    unmapped = _labels(config.get("unmapped_labels"), "unmapped_labels")
    mappings = config.get("mappings")
    if not isinstance(mappings, dict) or not mappings or not all(_text(label) for label in mappings):
        raise ValueError("Crosswalk: требуется непустой индекс точных меток mappings")
    if unknown & unmapped or (unknown | unmapped) & mappings.keys():
        raise ValueError("Crosswalk: метка объявлена в нескольких категориях")

    indexed = {}
    for label, rows in mappings.items():
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Crosswalk {label!r}: требуется хотя бы один явный кандидат")
        seen = set()
        indexed[label] = [_candidate(row, places, label, seen) for row in rows]
    return {
        "crosswalk_version": version,
        "source_field": "provenience",
        "unknown_labels": sorted(unknown),
        "unmapped_labels": sorted(unmapped),
        "mappings": indexed,
    }


def find_candidates(native: dict, crosswalk: dict) -> dict:
    """Вернуть кандидатов, сохранив метку и причину отсутствия соответствия."""
    label = native.get("provenience")
    result = {
        "label": label,
        "presence": "present",
        "status": "unknown",
        "candidates": [],
        "resolved_place_id": None,
    }
    if "provenience" not in native:
        return {**result, "presence": "absent", "reason": "absent"}
    if label is None:
        return {**result, "presence": "null", "reason": "null"}
    if not isinstance(label, str):
        return {**result, "presence": "invalid", "reason": "invalid_label_type"}
    if not label.strip():
        return {**result, "presence": "blank", "reason": "blank"}
    if label in crosswalk["unknown_labels"]:
        return {**result, "reason": "native_unknown_label"}

    candidates = crosswalk["mappings"].get(label)
    if candidates is None:
        return {
            **result,
            "status": "unmapped",
            "reason": "explicit_unmapped_label" if label in crosswalk["unmapped_labels"] else "label_not_listed",
        }
    return {
        **result,
        "status": "candidate" if len(candidates) == 1 else "ambiguous",
        "reason": "explicit_candidates",
        "candidates": [{**row, "sources": row["sources"].copy()} for row in candidates],
    }
