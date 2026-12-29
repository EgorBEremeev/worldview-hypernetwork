import copy
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from worldview.schemas import load_document, validate_manifest, validate_protocol, validate_registry

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml"
HASH = "a" * 64


@pytest.fixture
def registry():
    return load_document(REGISTRY)


@pytest.fixture
def protocol():
    return {
        "schema_version": "1.0", "experiment_id": "E03", "protocol_version": "1.0.0",
        "hypothesis_ids": ["H01", "H02"], "status": "frozen", "evidence_level": "B",
        "primary_outcome": "поток", "predictor": "связность", "null_models": ["линейная"],
        "alternative_models": ["насыщение"], "eligible_data": ["синтетические"],
        "exclusions": ["некорректные данные"], "parameters": {"n": 10},
        "split": "удержанная выборка", "uncertainty": "интервал", "negative_controls": ["нулевой"],
        "interpretation_limits": "не историческое свидетельство",
    }


@pytest.fixture
def manifest(protocol):
    return {
        "schema_version": "1.0", "run_id": "run-1", "experiment_id": "E03",
        "protocol_version": "1.0.0", "evidence_level": "B", "data_kind": "synthetic",
        "code": {"commit": "b" * 40, "version": "0.2.0", "sha256": HASH},
        "inputs": {"configs/experiments/e03.yaml": HASH, "hypotheses/protocols/e03.yaml": HASH,
                   "docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml": HASH},
        "environment": {"python": "3.12", "platform": "Windows"}, "parameters": {"n": 10},
        "seeds": [0, 42], "outputs": {"results.json": HASH, "run.log": HASH}, "deviations": [],
    }


def test_canonical_registry_and_valid_documents(registry, protocol, manifest):
    assert registry["common_design"]["fixed_clock_reference"]["numeric_value"] is None
    assert next(e for e in registry["experiments"] if e["id"] == "E02")["inputs"]["original_parameters"] is None
    assert validate_registry(registry) is None
    assert validate_protocol(protocol, registry) is None
    assert validate_manifest(manifest, protocol) is None


@pytest.mark.parametrize("text", ["a: 1\na: 2\n", '{"a": 1, "a": 2}', "a: .nan\n", "a: !!python/object:foo {}\n", "a: &loop [*loop]\n"])
def test_load_rejects_bad_yaml(text):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".yaml", delete=False) as file:
        path = Path(file.name)
        file.write(text)
    try:
        with pytest.raises(ValueError):
            load_document(path)
    finally:
        path.unlink()


@pytest.mark.parametrize("change", [
    lambda r: r["hypotheses"][0]["experiments"].append("E99"),
    lambda r: r["experiments"].append(copy.deepcopy(r["experiments"][0])),
    lambda r: r["experiments"][0].update(levels=["Z"]),
    lambda r: r["hypotheses"][0].update(status="done"),
    lambda r: r["experiments"][0].pop("primary_outcome"),
    lambda r: r["experiments"][0]["inputs"].update(K_star=0),
    lambda r: r["experiments"][1]["inputs"].pop("fitting_interval"),
    lambda r: r["experiments"][1]["inputs"].update(source_ids=[]),
    lambda r: r["experiments"][0]["inputs"].update(N=10.5),
    lambda r: r["experiments"][0]["inputs"].update(eta=1.1),
    lambda r: r["hypotheses"][0].update(id="H99"),
])
def test_invalid_registry(registry, change):
    change(registry)
    with pytest.raises(ValueError):
        validate_registry(registry)


@pytest.mark.parametrize("change", [
    lambda p: p.update(status="proposed"),
    lambda p: p.update(evidence_level="C"),
    lambda p: p.update(hypothesis_ids=["H03"]),
    lambda p: p.update(hypothesis_ids=["H99"]),
    lambda p: p.update(null_models=[]),
    lambda p: p.update(parameters=[]),
    lambda p: p.update(primary_outcome=" "),
    lambda p: p.update(protocol_version="1.0"),
    lambda p: p.update(protocol_version="１.0.0"),
])
def test_invalid_protocol(registry, protocol, change):
    change(protocol)
    with pytest.raises(ValueError):
        validate_protocol(protocol, registry)


@pytest.mark.parametrize("change", [
    lambda m: m.update(experiment_id="E04"),
    lambda m: m.update(data_kind="historical"),
    lambda m: m["code"].update(commit="123"),
    lambda m: m["inputs"].pop("docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml"),
    lambda m: m["outputs"].update({"../escape": HASH}),
    lambda m: m["outputs"].update({"manifest.json": HASH}),
    lambda m: m["outputs"].pop("results.json"),
    lambda m: m.update(seeds=[True]),
    lambda m: m.update(seeds=[-1]),
    lambda m: m.update(parameters={"x": float("inf")}),
])
def test_invalid_manifest(protocol, manifest, change):
    change(manifest)
    with pytest.raises(ValueError):
        validate_manifest(manifest, protocol)


def test_cli_registry():
    result = subprocess.run([sys.executable, "-X", "utf8", "-m", "worldview.schemas", "--registry", str(REGISTRY)],
                            capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr


def test_cli_invalid():
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".yaml", delete=False) as file:
        bad = Path(file.name)
        file.write("schema_version: '0'\n")
    try:
        result = subprocess.run([sys.executable, "-X", "utf8", "-m", "worldview.schemas", "--registry", str(bad)],
                                capture_output=True, text=True, encoding="utf-8")
        assert result.returncode == 1
    finally:
        bad.unlink()
