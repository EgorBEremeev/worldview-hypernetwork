"""Contract regression for versioned directions, ARD traces and source intake."""
import importlib.util
import shutil
from pathlib import Path

import pytest
import yaml

from worldview.schemas import load_document, validate_manifest, validate_protocol

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("verify_program", ROOT / "tools/verify_program.py")
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


@pytest.fixture()
def snapshot(tmp_path):
    for directory in ("docs", "ard", "data", "sources", "work"):
        shutil.copytree(ROOT / directory, tmp_path / directory,
                        ignore=shutil.ignore_patterns("raw", "staging", "normalized", "snapshots", "local", "inbox", "__pycache__"))
    return tmp_path


def edit_yaml(path, mutate):
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    mutate(doc)
    path.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")


def test_program_manifest_active_directions():
    counts = CHECK.verify(ROOT)
    assert counts["active_directions"] >= 2
    assert counts["versions"] >= 3
    assert counts["artifacts"] >= 9
    assert counts["hypotheses"] >= 16
    assert counts["experiments"] >= 17
    assert counts["ard_requirements"] >= 26


@pytest.mark.parametrize("target,change,error", [
    ("docs/program/program-manifest.yaml", lambda d: d["directions"]["individual-interactions"].update(active_version="9.9"), "active version missing"),
    ("ard/requirements.yaml", lambda d: d["requirements"][0]["sources"][0]["lines"].__setitem__(0, 1), "invalid ARD locator"),
    ("ard/requirements.yaml", lambda d: d["requirements"][0]["hypotheses"].append("H99"), "unresolved ARD trace"),
    ("sources/catalog.yaml", lambda d: d["entries"].append(d["entries"][0]), "duplicates: source ids"),
    ("work/status.yaml", lambda d: d["directions"]["multilevel-interactions"].update(program_version="9.9"), "work status version mismatch"),
])
def test_bad_traces_fail(snapshot, target, change, error):
    edit_yaml(snapshot / target, change)
    with pytest.raises(ValueError, match=error):
        CHECK.verify(snapshot)


def test_seminar_and_program_mutation_detected(snapshot):
    p = snapshot / "ard/seminar/2027-01-01 - Seminar II.md"
    content = p.read_bytes()
    p.write_bytes(content + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        CHECK.verify(snapshot)
    p.write_bytes(content)
    p = snapshot / "docs/program/worldview-hypernetwork-research-program-v2.0.md"
    p.write_bytes(p.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        CHECK.verify(snapshot)


def test_new_protocol_requires_explicit_registry_and_run_hash():
    registry = load_document(ROOT / "docs/program/worldview-hypernetwork-multilevel-hypotheses-v1.0.yaml")
    protocol = dict(schema_version="1.0", experiment_id="E13", protocol_version="1.0.0",
                    hypothesis_ids=["H12"], status="frozen", evidence_level="A", primary_outcome="C",
                    predictor="membership", null_models=["individual"], alternative_models=["collective"],
                    eligible_data=["synthetic"], exclusions=["unresolved"], parameters={"N": 20},
                    split="holdout", uncertainty="exact", negative_controls=["duplicates"],
                    interpretation_limits="not historical")
    with pytest.raises(ValueError, match="program_direction"):
        validate_protocol(protocol, registry)
    protocol.update(program_direction=registry["direction"], program_version=registry["program_version"],
                    registry_path=registry["registry_path"])
    validate_protocol(protocol, registry)
    h = "a" * 64
    manifest = dict(schema_version="1.0", run_id="fixture", experiment_id="E13", protocol_version="1.0.0",
                    evidence_level="A", data_kind="synthetic", code=dict(commit="b"*40, sha256=h, version="0.2.0"),
                    inputs={"configs/experiments/e13.yaml":h, "hypotheses/protocols/e13.yaml":h,
                            "docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml":h},
                    outputs={"results.json":h,"run.log":h}, environment=dict(python="3.12",platform="test"),
                    parameters={}, seeds=[1], deviations=[])
    with pytest.raises(ValueError, match="канонический реестр"):
        validate_manifest(manifest, protocol)
    manifest["inputs"][registry["registry_path"]] = h
    validate_manifest(manifest, protocol)
