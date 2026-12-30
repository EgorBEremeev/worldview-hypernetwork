"""Локальный разбор каталога ORACC с сохранением нативных метаданных."""

import json
import re
from pathlib import Path


_PROJECT = "epsd2/admin/ur3"
_MEMBER_ID = re.compile(r"[PQ][0-9]{6}")
_CATALOGUE_FIELDS = (
    "project", "xproject", "uri", "id_text", "id_composite", "bdtns_id", "external_id",
    "id", "id_text_int", "ark_number", "designation", "museum_no", "accession_no",
    "excavation_no", "seal_id", "provenience", "provenience_remarks", "period",
    "date_of_origin", "dates_referenced", "date_remarks", "genre", "supergenre",
    "subgenre", "subgenre_remarks", "object_type", "material", "language", "langs",
    "status", "public", "primary_publication", "publication_history", "publication_date",
    "date_entered", "date_updated", "author", "citation", "collection", "db_source",
)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"повтор ключа JSON {key!r}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"недопустимое значение JSON {value}")


def parse(path: Path) -> tuple[list[dict], list[dict]]:
    """Разобрать members в порядке файла. Адрес записи задаёт JSON Pointer."""
    try:
        with path.open(encoding="utf-8") as source:
            catalogue = json.load(
                source, object_pairs_hook=_unique_object, parse_constant=_invalid_constant
            )
    except (OSError, ValueError) as exc:
        raise ValueError(f"ORACC: ошибка чтения каталога {path}: {exc}") from exc

    if not isinstance(catalogue, dict) or catalogue.get("type") != "catalogue":
        raise ValueError("ORACC: ожидается JSON-объект типа catalogue")
    if catalogue.get("project") != _PROJECT:
        raise ValueError(f"ORACC: ожидается идентификатор проекта {_PROJECT}")
    members = catalogue.get("members")
    if not isinstance(members, dict):
        raise ValueError("ORACC: поле members должно быть JSON-объектом")

    records, issues = [], []
    for identifier, member in members.items():
        escaped_id = identifier.replace("~", "~0").replace("/", "~1")
        locator = f"/members/{escaped_id}"
        if not _MEMBER_ID.fullmatch(identifier):
            issues.append({"record_locator": locator, "reason": "invalid_member_id"})
            continue
        if not isinstance(member, dict):
            issues.append({"record_locator": locator, "reason": "invalid_member_object"})
            continue

        id_field = "id_text" if identifier.startswith("P") else "id_composite"
        if member.get(id_field) not in (None, identifier):
            issues.append({"record_locator": locator, "reason": "member_id_mismatch"})
            continue
        if member.get("project") not in (None, _PROJECT):
            issues.append({"record_locator": locator, "reason": "member_project_mismatch"})
            continue
        native = {field: member[field] for field in _CATALOGUE_FIELDS if field in member}
        if not native:
            issues.append({"record_locator": locator, "reason": "no_catalogue_fields"})
            continue
        records.append({
            "source_record_id": identifier,
            "record_locator": locator,
            "native": native,
        })
    return records, issues
