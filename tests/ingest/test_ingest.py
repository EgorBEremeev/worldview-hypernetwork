import hashlib
import json
import shutil
import tempfile
import uuid
from pathlib import Path

import pytest
import yaml

from worldview.ingest import runner
from worldview.ingest.__main__ import main


@pytest.fixture
def project(monkeypatch):
    parent = Path(tempfile.gettempdir()).resolve()
    root = parent / ("worldview-t04-" + uuid.uuid4().hex)
    root.mkdir()
    (root / "data/raw/SRC-006").mkdir(parents=True)
    (root / "data/staging").mkdir(parents=True)
    (root / "data/manifests").mkdir(parents=True)
    raw = root / "data/raw/SRC-006/source.json"
    raw.write_bytes(b"fixture")
    manifest = {
        "schema_version": "1.0", "source_id": "SRC-006", "dataset_name": "fixture", "adapter": "pleiades",
        "release_id": "snapshot", "release_basis": "test snapshot", "landing_page": "https://example.org/",
        "source_unit": "record", "geographic_scope": "test", "temporal_scope": "test",
        "observation_channel": ["test"], "coverage_documentation": "test", "access": "public",
        "license_verified": True, "license_label": "test", "license_uri": "https://example.org/license",
        "rights_evidence": ["https://example.org/rights"], "redistribution": "local_only", "attribution": "test",
        "depends_on": [], "status": "acquired", "files": [{"path": "data/raw/SRC-006/source.json",
            "uri": "https://example.org/source", "sha256": hashlib.sha256(b"fixture").hexdigest(),
            "file_size_bytes": 7, "retrieved_at_utc": "2026-12-30T00:00:00Z"}],
    }
    monkeypatch.setitem(runner.ADAPTERS, "pleiades", lambda path: ([{"source_record_id": "ID-1", "record_locator": "/items/0", "native": {"name": "x", "date": None}}], []))
    try:
        yield root, raw, manifest
    finally:
        assert root.parent == parent and root.name.startswith("worldview-t04-")
        shutil.rmtree(root)


def write_manifest(root, doc):
    path = root / "data/manifests/manifest.yaml"
    path.write_text(yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
    return path


def execute(root, doc, name="run"):
    return runner.ingest(write_manifest(root, doc), f"data/staging/{name}", root=root)


def test_repeat_and_cli(project, monkeypatch):
    root, _, doc = project
    path = write_manifest(root, doc)
    with monkeypatch.context() as context:
        context.chdir(root)
        assert main(["--manifest", str(path), "--out", "data/staging/a"]) == 0
        assert main(["--manifest", str(path), "--out", "data/staging/b"]) == 0
        assert main(["--manifest", str(path), "--out", "data/staging/a"]) == 1
    for name in ("records.jsonl", "issues.jsonl", "qc.json"):
        assert (root / "data/staging/a" / name).read_bytes() == (root / "data/staging/b" / name).read_bytes()
    qc = json.loads((root / "data/staging/a/qc.json").read_text(encoding="utf-8"))
    assert qc["status"] == "completed" and qc["counts"]["accepted_records"] == 1


def test_duplicate_ids_across_files(project, monkeypatch):
    root, raw, doc = project
    second = raw.with_name("other.json")
    second.write_bytes(b"second")
    doc["files"].append({**doc["files"][0], "path": "data/raw/SRC-006/other.json", "sha256": hashlib.sha256(b"second").hexdigest(), "file_size_bytes": 6})
    monkeypatch.setitem(runner.ADAPTERS, "pleiades", lambda p: ([{"source_record_id": "same", "record_locator": "/" + p.name, "native": {}}], []))
    qc = execute(root, doc)
    issues = [json.loads(line) for line in (root / "data/staging/run/issues.jsonl").read_text(encoding="utf-8").splitlines()]
    assert qc["counts"]["parsed_records"] == qc["counts"]["excluded_duplicate_records"] == qc["counts"]["issues"] == 2
    assert qc["counts"]["accepted_records"] == 0
    assert {i["record_locator"] for i in issues} == {"/other.json", "/source.json"}
    assert all(i["first_input_path"].endswith("other.json") for i in issues)


@pytest.mark.parametrize("field,value", [("access", "private"), ("license_verified", False), ("redistribution", "public"), ("landing_page", "http://example.org"), ("rights_evidence", ["https://"])])
def test_invalid_rights(project, field, value):
    root, _, doc = project
    doc[field] = value
    with pytest.raises(ValueError):
        execute(root, doc)
    assert not (root / "data/staging/run").exists()


@pytest.mark.parametrize("change", ["missing", "size", "hash"])
def test_all_files_verified_before_parsing(project, monkeypatch, change):
    root, raw, doc = project
    if change == "missing":
        raw.unlink()
    elif change == "size":
        doc["files"][0]["file_size_bytes"] = 8
    else:
        doc["files"][0]["sha256"] = "0" * 64
    called = []
    monkeypatch.setitem(runner.ADAPTERS, "pleiades", lambda path: called.append(path))
    with pytest.raises(ValueError):
        execute(root, doc)
    assert called == [] and not (root / "data/staging/run").exists()


def test_second_file_is_checked_before_first_parse(project, monkeypatch):
    root, _, doc = project
    doc["files"].append({**doc["files"][0], "path": "data/raw/SRC-006/z-missing.json"})
    called = []
    monkeypatch.setitem(runner.ADAPTERS, "pleiades", lambda path: called.append(path))
    with pytest.raises(ValueError):
        execute(root, doc)
    assert not called


def test_symlink_escape(project):
    root, raw, doc = project
    target = root / "outside.json"
    target.write_bytes(b"fixture")
    link = raw.with_name("link.json")
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("создание симлинков недоступно")
    doc["files"][0]["path"] = "data/raw/SRC-006/link.json"
    with pytest.raises(ValueError):
        execute(root, doc)


@pytest.mark.parametrize("bad", ["data/raw/SRC-006/../outside", "data/raw/SRC-006/../../escape", "data/raw/SRC-006/a\\..\\b", "C:/outside"])
def test_traversal(project, bad):
    root, _, doc = project
    doc["files"][0]["path"] = bad
    with pytest.raises(ValueError):
        execute(root, doc)


def test_output_outside_staging(project):
    root, _, doc = project
    with pytest.raises(ValueError):
        runner.ingest(write_manifest(root, doc), "data/staging/../escape", root=root)


def test_nonfinite_and_bad_adapter_rows(project, monkeypatch):
    root, _, doc = project
    doc["extra"] = float("nan")
    with pytest.raises(ValueError):
        execute(root, doc)
    doc.pop("extra")
    monkeypatch.setitem(runner.ADAPTERS, "pleiades", lambda p: ([{"source_record_id": "a", "record_locator": "/1", "native": {"n": float("inf")}}], []))
    with pytest.raises(ValueError):
        execute(root, doc)
    assert not (root / "data/staging/run").exists()


def test_issue_lineage(project, monkeypatch):
    root, _, doc = project
    monkeypatch.setitem(runner.ADAPTERS, "pleiades", lambda p: ([], [{"record_locator": "/items/3", "reason": "missing_id"}]))
    qc = execute(root, doc)
    issue = json.loads((root / "data/staging/run/issues.jsonl").read_text(encoding="utf-8"))
    assert qc["counts"]["issues"] == 1 and issue["source_id"] == "SRC-006" and issue["input_sha256"] == doc["files"][0]["sha256"]


def test_invalid_adapter_contract(project, monkeypatch):
    root, _, doc = project
    monkeypatch.setitem(runner.ADAPTERS, "pleiades", lambda p: None)
    with pytest.raises(ValueError, match="пару списков"):
        execute(root, doc)
    assert not (root / "data/staging/run").exists()


def test_source_and_adapter_must_match(project):
    root, _, doc = project
    doc["adapter"] = "oracc"
    with pytest.raises(ValueError, match="не соответствуют"):
        execute(root, doc)


@pytest.mark.parametrize("changed", ["raw", "manifest"])
def test_mutation_during_parse_fails(project, monkeypatch, changed):
    root, raw, doc = project
    def mutate(path):
        if changed == "raw":
            raw.write_bytes(b"changed")
        else:
            (root / "data/manifests/manifest.yaml").write_bytes(b"changed")
        return [], []
    monkeypatch.setitem(runner.ADAPTERS, "pleiades", mutate)
    with pytest.raises(ValueError):
        execute(root, doc)
    assert not (root / "data/staging/run").exists()


def test_qc_written_only_after_outputs(project, monkeypatch):
    root, _, doc = project
    original = Path.write_bytes
    def fail_on_issues(path, data):
        if path.name == "issues.jsonl":
            raise OSError("test failure")
        return original(path, data)
    monkeypatch.setattr(Path, "write_bytes", fail_on_issues)
    with pytest.raises(ValueError, match="ошибка записи"):
        execute(root, doc)
    assert (root / "data/staging/run/records.jsonl").exists()
    assert not (root / "data/staging/run/qc.json").exists()

def test_original_id_declared_in_manifest_must_match_source(project):
    root, _, doc = project
    doc["files"][0]["source_record_id"] = "ID-1"
    assert execute(root, doc, "matched")["counts"]["accepted_records"] == 1
    doc["files"][0]["source_record_id"] = "ID-2"
    with pytest.raises(ValueError, match="оригинальный ID"):
        execute(root, doc, "mismatch")
    assert not (root / "data/staging/mismatch").exists()
