"""Потоковый локальный T05 с проверкой происхождения T04."""

import hashlib
import importlib
import json
import re
from collections import Counter
from pathlib import Path, PurePosixPath

from worldview.ingest.runner import validate_manifest
from worldview.schemas import load_document


def _modules():
    return (
        importlib.import_module("worldview.harmonize.dates"),
        importlib.import_module("worldview.harmonize.space"),
        importlib.import_module("worldview.harmonize.crosswalk"),
    )


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _inside(path, parent, label):
    path, parent = path.resolve(), parent.resolve()
    if path == parent or not path.is_relative_to(parent):
        raise ValueError(f"{label}: путь вне разрешённого каталога")
    return path


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}: требуется непустая строка")
    return value


def _digest(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{label}: требуется SHA-256")
    return value


def _relative(value, label):
    _text(value, label)
    if ("\\" in value or ":" in value or PurePosixPath(value).is_absolute()
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise ValueError(f"{label}: требуется нормализованный относительный POSIX-путь")
    return value


def _json(value):
    try:
        return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"некорректные данные JSON: {exc}") from exc


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"повтор ключа {key!r}")
        result[key] = value
    return result


def _lines(path):
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            try:
                value = json.loads(line, object_pairs_hook=_pairs,
                                   parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
                _json(value)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path.name}:{line_no}: неверный JSON: {exc}") from exc
            yield line_no, value


def _stage(root, directory, source_id):
    staging = _inside(root / "data/staging", root, "staging")
    directory = _inside(Path(directory) if Path(directory).is_absolute() else root / directory,
                        staging, "staging input")
    paths = {name: _inside(directory / name, directory, name) for name in ("qc.json", "records.jsonl", "issues.jsonl")}
    before = {name: _hash(path) for name, path in paths.items()}
    qc = load_document(paths["qc.json"])
    if not isinstance(qc, dict) or qc.get("schema_version") != "1.0" or qc.get("status") != "completed" or qc.get("source_id") != source_id:
        raise ValueError(f"{directory}: неверный T04 QC или источник")
    _text(qc.get("release_id"), "release_id")
    outputs = qc.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError("T04 QC outputs: требуется словарь")
    for name in ("records.jsonl", "issues.jsonl"):
        if _digest(outputs.get(name), name) != before[name]:
            raise ValueError(f"{directory / name}: не совпадает с T04 QC")
    counts = qc.get("counts")
    if not isinstance(counts, dict):
        raise ValueError("T04 counts: требуется словарь")
    for name in ("inputs", "parsed_records", "accepted_records", "excluded_duplicate_records", "issues"):
        if type(counts.get(name)) is not int or counts[name] < 0:
            raise ValueError(f"T04 counts.{name}: требуется неотрицательное целое")
    if counts["parsed_records"] != counts["accepted_records"] + counts["excluded_duplicate_records"]:
        raise ValueError("T04 counts: несогласованное число записей")
    manifest_rel = _relative(qc.get("manifest_path"), "manifest_path")
    manifests = _inside(root / "data/manifests", root, "manifests")
    manifest_path = _inside(root / manifest_rel, manifests, "manifest")
    manifest_hash = _hash(manifest_path)
    if _digest(qc.get("manifest_sha256"), "manifest_sha256") != manifest_hash:
        raise ValueError("T04 манифест не совпадает с QC")
    manifest = load_document(manifest_path)
    validate_manifest(manifest)
    if (manifest["source_id"], manifest["release_id"]) != (source_id, qc["release_id"]):
        raise ValueError("T04 манифест не соответствует источнику и релизу QC")
    expected = {item["path"]: (item["sha256"], item["file_size_bytes"]) for item in manifest["files"]}
    listed = qc.get("inputs")
    if not isinstance(listed, list) or len(listed) != counts["inputs"]:
        raise ValueError("T04 QC inputs: неверный список")
    mapping = {}
    for item in listed:
        if not isinstance(item, dict):
            raise ValueError("T04 QC input: требуется словарь")
        path = _relative(item.get("path"), "input.path")
        digest = _digest(item.get("sha256"), "input.sha256")
        size = item.get("file_size_bytes")
        if type(size) is not int or size < 0 or path in mapping:
            raise ValueError("T04 QC input: некорректный размер или повтор")
        mapping[path] = (digest, size)
    if mapping != expected:
        raise ValueError("T04 QC inputs не совпадают с манифестом")
    return {"directory": directory, "paths": paths, "hashes": before, "manifest_path": manifest_path,
            "manifest_hash": manifest_hash, "manifest": manifest, "qc": qc, "inputs": {item["path"]: item for item in manifest["files"]}}


def _check_row(row, stage, label, issue=False):
    if not isinstance(row, dict):
        raise ValueError(f"{label}: ожидается объект")
    for field in ("source_id", "release_id", "record_locator", "input_path", "input_sha256"):
        _text(row.get(field), f"{label}.{field}")
    qc = stage["qc"]
    if (row["source_id"], row["release_id"]) != (qc["source_id"], qc["release_id"]):
        raise ValueError(f"{label}: источник или релиз не совпадает с QC")
    manifest_file = stage["inputs"].get(row["input_path"])
    if manifest_file is None or row["input_sha256"] != manifest_file["sha256"]:
        raise ValueError(f"{label}: происхождение не совпадает с T04 inputs")
    if issue:
        _text(row.get("reason"), f"{label}.reason")
    else:
        record_id = _text(row.get("source_record_id"), f"{label}.source_record_id")
        expected_id = manifest_file.get("source_record_id")
        if expected_id is not None and record_id != expected_id:
            raise ValueError(f"{label}: source_record_id не совпадает с исходным файлом в манифесте")
        native = row.get("native")
        if not isinstance(native, dict):
            raise ValueError(f"{label}.native: требуется объект")
        locator = "$"
        if row["source_id"] == "SRC-008":
            if not re.fullmatch(r"[PQ][0-9]{6}", record_id):
                raise ValueError(f"{label}: неверный идентификатор ORACC")
            id_field = "id_text" if record_id.startswith("P") else "id_composite"
            if native.get(id_field) not in (None, record_id):
                raise ValueError(f"{label}: native.{id_field} не совпадает с source_record_id")
            locator = f"/members/{record_id}"
        if row["record_locator"] != locator:
            raise ValueError(f"{label}: record_locator не совпадает с ожидаемым {locator}")


def _write(stream, obj):
    stream.write(_json(obj))


def harmonize(oracc, pleiades, crosswalk, out, *, root=None):
    """Создать новый каталог T05; отсутствие qc.json означает незавершённый результат."""
    root = Path.cwd().resolve() if root is None else Path(root).resolve()
    stages = {"SRC-006": _stage(root, pleiades, "SRC-006"), "SRC-008": _stage(root, oracc, "SRC-008")}
    configs = _inside(root / "configs/reconstructions", root, "configs/reconstructions")
    crosswalk_path = _inside(Path(crosswalk) if Path(crosswalk).is_absolute() else root / crosswalk, configs, "crosswalk")
    config_hash = _hash(crosswalk_path)
    config = load_document(crosswalk_path)
    normalized = _inside(root / "data/normalized", root, "normalized")
    target = _inside(Path(out) if Path(out).is_absolute() else root / out, normalized, "out")
    if target.exists():
        raise ValueError("out: каталог уже существует")
    dates, space, xwalk = _modules()
    target.mkdir(parents=False, exist_ok=False)
    seen, places = {}, {}
    counts = Counter()
    date_status, date_kinds, candidate_status = Counter(), Counter(), Counter()
    with (target / "evidence.jsonl").open("xb") as evidence, (target / "places.jsonl").open("xb") as places_out, (target / "issues.jsonl").open("xb") as issues_out:
        for source_id in ("SRC-006", "SRC-008"):
            stage = stages[source_id]
            issue_count = 0
            for line_no, row in _lines(stage["paths"]["issues.jsonl"]):
                _check_row(row, stage, f"{source_id} issues.jsonl:{line_no}", issue=True)
                _write(issues_out, {"kind": "t04_issue", "source_record": row})
                issue_count += 1
            if issue_count != stage["qc"]["counts"]["issues"]:
                raise ValueError(f"{source_id}: число issues не соответствует QC")
            if source_id == "SRC-008":
                built = xwalk.build_crosswalk(config, places)
            count = 0
            for line_no, row in _lines(stage["paths"]["records.jsonl"]):
                label = f"{source_id} records.jsonl:{line_no}"
                _check_row(row, stage, label)
                identity = (source_id, row["release_id"], row["source_record_id"])
                if identity in seen:
                    raise ValueError(f"{label}: повтор {identity!r}; первое вхождение {seen[identity]}")
                seen[identity] = label
                count += 1
                entry = {"source_id": source_id, "release_id": row["release_id"],
                         "source_record_id": row["source_record_id"], "source_record": row}
                if source_id == "SRC-006":
                    support = space.place_support(row["native"])
                    if not isinstance(support, dict) or support.get("place_id") != row["source_record_id"]:
                        raise ValueError(f"{label}: place_id не совпадает с исходным ID")
                    if not {"uri", "representative_position", "locations", "names", "issues"} <= support.keys() or not isinstance(support["issues"], list):
                        raise ValueError(f"{label}: неполная пространственная поддержка")
                    for problem in support["issues"]:
                        if not isinstance(problem, dict):
                            raise ValueError(f"{label}: неверная пространственная диагностика")
                        _text(problem.get("record_locator"), f"{label}.issue.record_locator")
                        _text(problem.get("reason"), f"{label}.issue.reason")
                        _write(issues_out, {"kind": "place_issue", "source_id": source_id,
                                           "release_id": row["release_id"], "source_record_id": row["source_record_id"],
                                           "record_locator": row["record_locator"], "input_path": row["input_path"],
                                           "input_sha256": row["input_sha256"], "detail": problem})
                        counts["harmonization_issues"] += 1
                    places[row["source_record_id"]] = support
                    _write(places_out, {**entry, "place_support": support})
                    entry["place_ref"] = {"source_id": source_id, "release_id": row["release_id"], "source_record_id": row["source_record_id"]}
                else:
                    times = dates.oracc_time(row["native"])
                    candidates = xwalk.find_candidates(row["native"], built)
                    if not isinstance(times, list) or not isinstance(candidates, dict):
                        raise ValueError(f"{label}: неверный ответ модулей гармонизации")
                    if (not {"label", "status", "candidates", "resolved_place_id"} <= candidates.keys()
                            or not isinstance(candidates["candidates"], list)
                            or candidates.get("status") not in ("unknown", "unmapped", "candidate", "ambiguous")
                            or candidates.get("resolved_place_id", "missing") is not None):
                        raise ValueError(f"{label}: неверный статус кандидатов")
                    for time in times:
                        if (not isinstance(time, dict)
                                or not {"field", "presence", "raw", "kind", "components", "absolute_interval"} <= time.keys()
                                or time["presence"] not in ("absent", "null", "blank", "present")):
                            raise ValueError(f"{label}: неверная временная поддержка")
                        date_status[f"{time.get('field')}:{time.get('presence')}"] += 1
                        _text(time["kind"], f"{label}.time.kind")
                        date_kinds[f"{time['field']}:{time['kind']}"] += 1
                    if len(times) != 4 or {time["field"] for time in times} != {"period", "date_of_origin", "dates_referenced", "date_remarks"}:
                        raise ValueError(f"{label}: отсутствуют или повторяются нативные поля времени")
                    candidate_status[candidates["status"]] += 1
                    if candidates["status"] in ("unmapped", "ambiguous"):
                        _write(issues_out, {"kind": "place_candidates", "source_id": source_id,
                                           "release_id": row["release_id"], "source_record_id": row["source_record_id"],
                                           "record_locator": row["record_locator"], "input_path": row["input_path"],
                                           "input_sha256": row["input_sha256"], "detail": candidates})
                        counts["harmonization_issues"] += 1
                    entry.update({"time_support": times, "place_candidates": candidates})
                _write(evidence, entry)
            if count != stage["qc"]["counts"]["accepted_records"]:
                raise ValueError(f"{source_id}: число записей не соответствует QC")
            counts[source_id] = count
            counts["t04_issues"] += issue_count
    counts.setdefault("harmonization_issues", 0)
    for source_id, stage in stages.items():
        for name, path in stage["paths"].items():
            if _hash(path) != stage["hashes"][name]:
                raise ValueError(f"{source_id} {name}: вход изменился при обработке")
        if _hash(stage["manifest_path"]) != stage["manifest_hash"]:
            raise ValueError(f"{source_id}: манифест изменился при обработке")
    if _hash(crosswalk_path) != config_hash:
        raise ValueError("crosswalk изменился при обработке")
    qc = {
        "schema_version": "1.0", "status": "completed",
        "inputs_qc_sha256": {source_id: stage["hashes"]["qc.json"] for source_id, stage in stages.items()},
        "crosswalk_sha256": config_hash, "counts": dict(counts),
        "date_presence": dict(date_status), "date_kind": dict(date_kinds),
        "candidate_status": dict(candidate_status),
        "source_releases": {
            source_id: {
                "release_id": stage["manifest"]["release_id"],
                "manifest_sha256": stage["manifest_hash"],
                "declared_dependencies": stage["manifest"]["depends_on"],
                "redistribution": stage["manifest"]["redistribution"],
            }
            for source_id, stage in stages.items()
        },
        "outputs": {name: _hash(target / name) for name in ("evidence.jsonl", "places.jsonl", "issues.jsonl")},
    }
    (target / "qc.json").write_bytes(_json(qc))
    return qc
