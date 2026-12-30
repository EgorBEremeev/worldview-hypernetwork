"""Контракт происхождения и общий локальный конвейер T04."""

import hashlib
import importlib
import json
import re
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from worldview.schemas import load_document


def _pleiades(path):
    return importlib.import_module("worldview.ingest.pleiades").parse(path)


def _oracc(path):
    return importlib.import_module("worldview.ingest.oracc").parse(path)


ADAPTERS = {"pleiades": _pleiades, "oracc": _oracc}
SOURCE_ADAPTERS = {"SRC-006": "pleiades", "SRC-008": "oracc"}


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}: требуется непустая строка")
    return value


def _url(value, label):
    value = _text(value, label)
    try:
        url = urlsplit(value)
        if (url.scheme != "https" or not url.hostname or url.username is not None
                or url.password is not None or any(c.isspace() for c in value)):
            raise ValueError
        _ = url.port
    except ValueError as exc:
        raise ValueError(f"{label}: требуется корректный HTTPS URL") from exc


def _list(value, label, empty=False):
    if not isinstance(value, list) or (not value and not empty):
        raise ValueError(f"{label}: требуется список строк")
    for item in value:
        _text(item, label)


def _relative(value, label):
    _text(value, label)
    if ("\\" in value or ":" in value or PurePosixPath(value).is_absolute()
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise ValueError(f"{label}: требуется нормализованный относительный POSIX-путь")
    return value


def _inside(path, parent, label):
    path, parent = path.resolve(), parent.resolve()
    if not path.is_relative_to(parent) or path == parent:
        raise ValueError(f"{label}: путь вне разрешённого каталога")
    return path


def validate_manifest(doc):
    """Проверить структуру и заявленные права, без проверки внешних источников."""
    if not isinstance(doc, dict):
        raise ValueError("манифест должен быть словарём")
    _json_bytes(doc)
    if doc.get("schema_version") != "1.0":
        raise ValueError("schema_version: требуется строка 1.0")
    for field in ("source_id", "dataset_name", "adapter", "release_id", "release_basis", "source_unit", "geographic_scope", "temporal_scope", "coverage_documentation", "license_label", "attribution"):
        _text(doc.get(field), field)
    if not re.fullmatch(r"SRC-[0-9]{3}", doc["source_id"]):
        raise ValueError("source_id: ожидается SRC-NNN")
    if doc["adapter"] not in ADAPTERS:
        raise ValueError("adapter: неизвестный адаптер")
    if SOURCE_ADAPTERS.get(doc["source_id"]) != doc["adapter"]:
        raise ValueError("source_id и adapter не соответствуют пилотным каналам")
    for field in ("landing_page", "license_uri"):
        _url(doc.get(field), field)
    for field in ("observation_channel", "rights_evidence"):
        _list(doc.get(field), field)
    for value in doc["rights_evidence"]:
        _url(value, "rights_evidence")
    _list(doc.get("depends_on"), "depends_on", empty=True)
    if doc.get("access") != "public" or doc.get("license_verified") is not True or doc.get("redistribution") != "local_only" or doc.get("status") != "acquired":
        raise ValueError("права или статус не удовлетворяют контракту T04")
    files = doc.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("files: требуется непустой список")
    paths = set()
    for entry in files:
        if not isinstance(entry, dict):
            raise ValueError("files: ожидается словарь")
        path = _relative(entry.get("path"), "files.path")
        if not path.startswith(f"data/raw/{doc['source_id']}/"):
            raise ValueError("files.path: файл должен находиться в data/raw/<source_id>")
        if path in paths:
            raise ValueError("files.path: повтор пути")
        paths.add(path)
        _url(entry.get("uri"), "files.uri")
        if "source_record_id" in entry:
            _text(entry["source_record_id"], "files.source_record_id")
        if not isinstance(entry.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
            raise ValueError("files.sha256: ожидается SHA-256 в нижнем регистре")
        if type(entry.get("file_size_bytes")) is not int or entry["file_size_bytes"] < 0:
            raise ValueError("files.file_size_bytes: требуется неотрицательное целое")
        timestamp = _text(entry.get("retrieved_at_utc"), "files.retrieved_at_utc")
        try:
            date = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            if date.tzinfo is None or date.utcoffset() != timedelta(0) or "T" not in timestamp:
                raise ValueError
        except ValueError as exc:
            raise ValueError("files.retrieved_at_utc: требуется дата и время ISO UTC") from exc


def _json_bytes(value):
    try:
        return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError(f"данные адаптера не сериализуются в конечный JSON: {exc}") from exc


def _file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_file(root, source, item):
    path = _inside(root / Path(item["path"]), source, "files.path")
    try:
        if not path.is_file() or path.stat().st_size != item["file_size_bytes"]:
            raise ValueError(f"{item['path']}: отсутствует или неверный размер")
        if _file_hash(path) != item["sha256"]:
            raise ValueError(f"{item['path']}: неверный SHA-256")
    except OSError as exc:
        raise ValueError(f"{item['path']}: {exc}") from exc
    return path


def _row(row, kind):
    if not isinstance(row, dict):
        raise ValueError(f"{kind}: ожидается словарь")
    _text(row.get("record_locator"), f"{kind}.record_locator")
    if kind == "record":
        _text(row.get("source_record_id"), "record.source_record_id")
        if not isinstance(row.get("native"), dict):
            raise ValueError("record.native: требуется словарь")
    else:
        _text(row.get("reason"), "issue.reason")
    _json_bytes(row)


def ingest(manifest_path, out, *, root=None):
    """Проверить все raw, разобрать, затем создать новый каталог staging."""
    root = Path.cwd().resolve() if root is None else Path(root).resolve()
    manifests = _inside(root / "data/manifests", root, "manifests")
    manifest_path = _inside(Path(manifest_path) if Path(manifest_path).is_absolute() else root / manifest_path, manifests, "manifest")
    try:
        manifest_hash = _file_hash(manifest_path)
    except OSError as exc:
        raise ValueError(f"манифест недоступен: {exc}") from exc
    doc = load_document(manifest_path)
    validate_manifest(doc)
    staging = _inside(root / "data/staging", root, "staging")
    raw = _inside(root / "data/raw", root, "raw")
    source = _inside(raw / doc["source_id"], raw, "source")
    target = _inside(Path(out) if Path(out).is_absolute() else root / out, staging, "out")
    if target.exists():
        raise ValueError("out: каталог уже существует")
    checked = []
    for item in sorted(doc["files"], key=lambda entry: entry["path"]):
        checked.append((item, _check_file(root, source, item)))
    rows, issues, first, duplicates = [], [], {}, set()
    adapter = ADAPTERS[doc["adapter"]]
    for item, path in checked:
        parsed = adapter(path)
        if not isinstance(parsed, tuple) or len(parsed) != 2:
            raise ValueError("адаптер должен возвращать пару списков")
        records, errors = parsed
        if not isinstance(records, list) or not isinstance(errors, list):
            raise ValueError("адаптер должен возвращать два списка")
        context = {
            "source_id": doc["source_id"], "release_id": doc["release_id"],
            "input_path": item["path"], "input_sha256": item["sha256"],
        }
        for error in errors:
            _row(error, "issue")
            issues.append({**error, **context})
        for record in records:
            _row(record, "record")
            row = {**record, **context}
            ident = row["source_record_id"]
            if ident in first:
                duplicates.add(ident)
            else:
                first[ident] = (item["path"], row["record_locator"])
            rows.append(row)
        expected_id = item.get("source_record_id")
        if expected_id is not None and (len(records) != 1 or records[0]["source_record_id"] != expected_id):
            raise ValueError(f"{item['path']}: оригинальный ID не совпадает с заявленным в манифесте")
    accepted = [row for row in rows if row["source_record_id"] not in duplicates]
    for row in rows:
        ident = row["source_record_id"]
        if ident in duplicates:
            issue = {key: row[key] for key in (
                "source_id", "release_id", "input_path", "input_sha256",
                "source_record_id", "record_locator",
            )}
            issue.update({
                "reason": "duplicate_source_record_id", "first_input_path": first[ident][0],
                "first_record_locator": first[ident][1],
            })
            issues.append(issue)
    try:
        if _file_hash(manifest_path) != manifest_hash:
            raise ValueError("манифест изменился во время разбора")
    except OSError as exc:
        raise ValueError(f"манифест недоступен после разбора: {exc}") from exc
    for item, _ in checked:
        _check_file(root, source, item)
    records_data = b"".join(_json_bytes(row) for row in accepted)
    issues_data = b"".join(_json_bytes(row) for row in issues)
    counts = {
        "inputs": len(checked), "parsed_records": len(rows), "accepted_records": len(accepted),
        "excluded_duplicate_records": len(rows) - len(accepted), "issues": len(issues),
    }
    qc = {
        "schema_version": "1.0", "status": "completed", "source_id": doc["source_id"],
        "release_id": doc["release_id"], "manifest_path": manifest_path.relative_to(root).as_posix(),
        "manifest_sha256": manifest_hash,
        "inputs": [{"path": item["path"], "sha256": item["sha256"],
                    "file_size_bytes": item["file_size_bytes"]} for item, _ in checked],
        "counts": counts,
        "outputs": {"records.jsonl": hashlib.sha256(records_data).hexdigest(),
                    "issues.jsonl": hashlib.sha256(issues_data).hexdigest()},
    }
    qc_data = _json_bytes(qc)
    try:
        target.mkdir(parents=False, exist_ok=False)
        (target / "records.jsonl").write_bytes(records_data)
        (target / "issues.jsonl").write_bytes(issues_data)
        (target / "qc.json").write_bytes(qc_data)
    except OSError as exc:
        raise ValueError(f"ошибка записи staging: {exc}") from exc
    return qc
