import hashlib
import json
import shutil
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from worldview.harmonize import runner


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(root, source, adapter, rows, issues=()):
    release = "snapshot"
    raw_path = f"data/raw/{source}/fixture.json"
    digest = "a" * 64
    manifest = {
        "schema_version": "1.0", "source_id": source, "dataset_name": "fixture", "adapter": adapter,
        "release_id": release, "release_basis": "test", "landing_page": "https://example.org/",
        "source_unit": "record", "geographic_scope": "test", "temporal_scope": "test",
        "observation_channel": ["test"], "coverage_documentation": "test", "access": "public",
        "license_verified": True, "license_label": "test", "license_uri": "https://example.org/license",
        "rights_evidence": ["https://example.org/rights"], "redistribution": "local_only", "attribution": "test",
        "depends_on": [], "status": "acquired", "files": [{"path": raw_path, "uri": "https://example.org/raw",
            "sha256": digest, "file_size_bytes": 1, "retrieved_at_utc": "2026-12-30T00:00:00Z"}],
    }
    manifest_path = root / f"data/manifests/{source}.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    directory = root / f"data/staging/{source}"
    directory.mkdir()
    context = {"source_id": source, "release_id": release, "input_path": raw_path, "input_sha256": digest}
    records = [{**row, **context} for row in rows]
    errors = [{**row, **context} for row in issues]
    (directory / "records.jsonl").write_bytes(b"".join(map(encoded, records)))
    (directory / "issues.jsonl").write_bytes(b"".join(map(encoded, errors)))
    qc = {"schema_version": "1.0", "status": "completed", "source_id": source, "release_id": release,
          "manifest_path": manifest_path.relative_to(root).as_posix(), "manifest_sha256": sha(manifest_path),
          "inputs": [{"path": raw_path, "sha256": digest, "file_size_bytes": 1}],
          "counts": {"inputs": 1, "parsed_records": len(rows), "accepted_records": len(rows),
                     "excluded_duplicate_records": 0, "issues": len(issues)},
          "outputs": {name: sha(directory / name) for name in ("records.jsonl", "issues.jsonl")}}
    (directory / "qc.json").write_bytes(encoded(qc))
    return directory


def rebuild_qc(directory, count=None):
    path = directory / "qc.json"
    qc = json.loads(path.read_text(encoding="utf-8"))
    for name in ("records.jsonl", "issues.jsonl"):
        qc["outputs"][name] = sha(directory / name)
    if count is not None:
        qc["counts"]["parsed_records"] = qc["counts"]["accepted_records"] = count
    path.write_bytes(encoded(qc))


@pytest.fixture
def project(monkeypatch):
    parent = Path(tempfile.gettempdir()).resolve()
    root = parent / ("worldview-t05-" + uuid.uuid4().hex)
    root.mkdir()
    for name in ("data/staging", "data/manifests", "data/normalized", "configs/reconstructions"):
        (root / name).mkdir(parents=True)
    pleiades = stage(root, "SRC-006", "pleiades", [{"source_record_id": "123", "record_locator": "$", "native": {"id": "123"}}])
    oracc = stage(root, "SRC-008", "oracc", [{"source_record_id": "P000001", "record_locator": "/members/P000001", "native": {"provenience": "Ur", "date_of_origin": None}}],
                  [{"record_locator": "/members/P000002", "reason": "invalid"}])
    config = root / "configs/reconstructions/crosswalk.yaml"
    config.write_text("schema_version: '1.0'\n", encoding="utf-8")
    dates = SimpleNamespace(oracc_time=lambda native: [
        {"field": field, "presence": "null" if field == "date_of_origin" else "absent", "raw": None,
         "kind": "unknown", "components": None, "absolute_interval": None}
        for field in ("period", "date_of_origin", "dates_referenced", "date_remarks")
    ])
    space = SimpleNamespace(place_support=lambda native: {"place_id": native["id"], "uri": "https://example.org", "representative_position": [1, 2], "locations": [], "names": [], "issues": []})
    cross = SimpleNamespace(build_crosswalk=lambda config, places: places,
                            find_candidates=lambda native, built: {"label": native["provenience"], "status": "candidate", "candidates": ["123"], "resolved_place_id": None})
    monkeypatch.setattr(runner, "_modules", lambda: (dates, space, cross))
    try:
        yield root, oracc, pleiades, config
    finally:
        assert root.parent == parent and root.name.startswith("worldview-t05-")
        shutil.rmtree(root)


def run(project, name="run"):
    root, oracc, pleiades, config = project
    return runner.harmonize(oracc, pleiades, config, f"data/normalized/{name}", root=root)


def test_repeat_and_provenance(project):
    root, _, _, _ = project
    qc = run(project, "one")
    run(project, "two")
    for name in ("evidence.jsonl", "issues.jsonl", "places.jsonl", "qc.json"):
        assert (root / "data/normalized/one" / name).read_bytes() == (root / "data/normalized/two" / name).read_bytes()
    rows = [json.loads(line) for line in (root / "data/normalized/one/evidence.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[1]["source_record"]["native"]["date_of_origin"] is None
    assert rows[1]["place_candidates"]["resolved_place_id"] is None
    assert "representative_position" not in rows[1]
    assert qc["candidate_status"] == {"candidate": 1} and qc["date_presence"]["date_of_origin:null"] == 1
    with pytest.raises(ValueError, match="уже существует"):
        run(project, "one")


def test_corrupt_hash(project):
    _, oracc, _, _ = project
    (oracc / "records.jsonl").write_bytes(b"bad")
    with pytest.raises(ValueError, match="не совпадает"):
        run(project)


def test_duplicate_ids_addressed(project):
    root, oracc, _, _ = project
    path = oracc / "records.jsonl"
    path.write_bytes(path.read_bytes() * 2)
    rebuild_qc(oracc, 2)
    with pytest.raises(ValueError, match="records.jsonl:2.*первое вхождение"):
        run(project)
    assert not (root / "data/normalized/run/qc.json").exists()


def test_bad_provenance(project):
    _, oracc, _, _ = project
    path = oracc / "records.jsonl"
    row = json.loads(path.read_text(encoding="utf-8"))
    row["input_sha256"] = "b" * 64
    path.write_bytes(encoded(row))
    rebuild_qc(oracc)
    with pytest.raises(ValueError, match="происхождение"):
        run(project)


def test_swapped_place_inputs_rejected(project):
    root, _, pleiades, _ = project
    qc_path = pleiades / "qc.json"
    qc = json.loads(qc_path.read_bytes())
    manifest_path = root / qc["manifest_path"]
    manifest = yaml.safe_load(manifest_path.read_bytes())
    first_file = manifest["files"][0]
    first_file["source_record_id"] = "123"
    second_file = {**first_file, "path": "data/raw/SRC-006/other.json",
                   "sha256": "b" * 64, "source_record_id": "456"}
    manifest["files"].append(second_file)
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    qc["manifest_sha256"] = sha(manifest_path)
    qc["inputs"].append({key: second_file[key] for key in ("path", "sha256", "file_size_bytes")})
    qc["counts"]["inputs"] = 2
    qc_path.write_bytes(encoded(qc))

    records_path = pleiades / "records.jsonl"
    first = json.loads(records_path.read_bytes())
    second = {**first, "source_record_id": "456", "native": {"id": "456"}}
    for key in ("path", "sha256"):
        second[f"input_{key}"] = second_file[key]
    records_path.write_bytes(encoded(first) + encoded(second))
    rebuild_qc(pleiades, 2)
    assert run(project, name="original")["counts"]["SRC-006"] == 2

    for key in ("input_path", "input_sha256"):
        first[key], second[key] = second[key], first[key]
    records_path.write_bytes(encoded(first) + encoded(second))
    rebuild_qc(pleiades)
    with pytest.raises(ValueError, match="source_record_id не совпадает с исходным файлом"):
        run(project)
    assert not (root / "data/normalized/run/qc.json").exists()


@pytest.mark.parametrize(("changes", "message"), [
    ({"record_locator": "/members/P999999"}, "record_locator"),
    ({"native": {"id_text": "P999999"}}, "native.id_text"),
])
def test_oracc_record_identity_must_match_provenance(project, changes, message):
    root, oracc, _, _ = project
    path = oracc / "records.jsonl"
    row = json.loads(path.read_bytes())
    path.write_bytes(encoded({**row, **changes}))
    rebuild_qc(oracc)
    with pytest.raises(ValueError, match=message):
        run(project)
    assert not (root / "data/normalized/run/qc.json").exists()


def test_missing_or_changed_qc(project):
    _, oracc, _, _ = project
    qc = oracc / "qc.json"
    value = json.loads(qc.read_text(encoding="utf-8"))
    value["counts"]["accepted_records"] = 2
    qc.write_bytes(encoded(value))
    with pytest.raises(ValueError, match="counts"):
        run(project)


def test_input_changes_during_processing(project, monkeypatch):
    root, oracc, _, _ = project
    dates, space, cross = runner._modules()
    original = dates.oracc_time
    def mutate(native):
        (oracc / "issues.jsonl").write_bytes(b"changed")
        return original(native)
    dates.oracc_time = mutate
    monkeypatch.setattr(runner, "_modules", lambda: (dates, space, cross))
    with pytest.raises(ValueError, match="изменился"):
        run(project)
    assert not (root / "data/normalized/run/qc.json").exists()


def test_no_resolved_candidate(project, monkeypatch):
    root, _, _, _ = project
    dates, space, cross = runner._modules()
    cross.find_candidates = lambda native, built: {"status": "candidate", "resolved_place_id": "123"}
    monkeypatch.setattr(runner, "_modules", lambda: (dates, space, cross))
    with pytest.raises(ValueError, match="статус"):
        run(project)
    assert not (root / "data/normalized/run/qc.json").exists()


def test_place_issue_has_both_locators_and_provenance(project, monkeypatch):
    root, _, _, _ = project
    dates, space, cross = runner._modules()
    base = space.place_support
    space.place_support = lambda native: {**base(native), "issues": [{"record_locator": "$.locations[0]", "reason": "invalid_geometry"}]}
    monkeypatch.setattr(runner, "_modules", lambda: (dates, space, cross))
    qc = run(project)
    issues = [json.loads(line) for line in (root / "data/normalized/run/issues.jsonl").read_text(encoding="utf-8").splitlines()]
    issue = next(item for item in issues if item["kind"] == "place_issue")
    assert issue["record_locator"] == "$" and issue["detail"]["record_locator"] == "$.locations[0]"
    assert issue["input_sha256"] == "a" * 64 and qc["counts"]["harmonization_issues"] == 1
