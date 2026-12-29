"""Проверка артефактов и воспроизведения через точку входа T03."""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

import pytest

from worldview.schemas import load_document, validate_manifest, validate_protocol


ROOT = Path(__file__).resolve().parents[2]
REGISTRY = Path("docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml")
PROTOCOL = Path("hypotheses/protocols/E05-v1.0.0.yaml")
CONFIG = Path("configs/experiments/E05-v1.0.0.yaml")


@pytest.fixture
def smoke_workspace():
    workspace = ROOT / "experiments" / "runs" / f"test-cli-{uuid4().hex}"
    workspace.mkdir()
    try:
        for name in (REGISTRY, PROTOCOL, Path("uv.lock")):
            target = workspace / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)

        config = load_document(ROOT / CONFIG)
        config["mode"] = "smoke"
        config["parameters"]["pairs_per_world"] = 6
        config["split"] = {
            "train": {"first_seed": 801, "count": 4},
            "holdout": {"first_seed": 811, "count": 6},
        }
        config["uncertainty"]["bootstrap_seed"] = 821
        config["uncertainty"]["replicates"] = 40
        (workspace / CONFIG).parent.mkdir(parents=True)
        save_config(workspace, config)
        yield workspace
    finally:
        shutil.rmtree(workspace)


def save_config(workspace, config):
    (workspace / CONFIG).write_text(json.dumps(config), encoding="utf-8")


def invoke(workspace, run_id, *, env=None):
    return subprocess.run(
        [
            sys.executable, "-X", "utf8", "-m", "worldview.simulate",
            "--config", CONFIG.as_posix(), "--out", f"experiments/runs/{run_id}",
        ],
        cwd=workspace, env=env, capture_output=True, encoding="utf-8", timeout=30,
    )


def test_cli_smoke_reproduces_results_and_manifest_hashes(smoke_workspace):
    registry = load_document(smoke_workspace / REGISTRY)
    protocol = load_document(smoke_workspace / PROTOCOL)
    validate_protocol(protocol, registry)
    runs = smoke_workspace / "experiments" / "runs"
    for run_id in ("initial", "repeat"):
        process = invoke(smoke_workspace, run_id)
        assert process.returncode == 0, process.stderr
        artifacts = runs / run_id
        manifest = load_document(artifacts / "manifest.json")
        validate_manifest(manifest, protocol)
        assert manifest["run_id"] == run_id
        assert manifest["seeds"] == [801, 802, 803, 804, 811, 812, 813, 814, 815, 816, 821]
        assert manifest["parameters"]["mode"] == "smoke"
        assert manifest["deviations"]
        for base, checksums in (
            (smoke_workspace, manifest["inputs"]), (artifacts, manifest["outputs"])
        ):
            for name, expected in checksums.items():
                assert sha256((base / name).read_bytes()).hexdigest() == expected
        results = load_document(artifacts / "results.json")
        assert results["mode"] == "smoke"
        assert results["data_kind"] == "synthetic"

    original = runs / "initial" / "manifest.json"
    before = original.read_bytes()
    assert invoke(smoke_workspace, "initial").returncode != 0
    assert original.read_bytes() == before
    assert (runs / "initial" / "results.json").read_bytes() == (
        runs / "repeat" / "results.json"
    ).read_bytes()


def test_full_mode_rejects_modified_config_before_creating_output(smoke_workspace):
    config = load_document(smoke_workspace / CONFIG)
    config["mode"] = "full"
    save_config(smoke_workspace, config)
    process = invoke(smoke_workspace, "tampered-config")
    assert process.returncode == 2, process.stderr
    assert "sha-256" in process.stderr.lower()
    assert not (smoke_workspace / "experiments" / "runs" / "tampered-config").exists()

def test_full_mode_rejects_consistently_edited_inputs_outside_committed_version(smoke_workspace):
    config = load_document(smoke_workspace / CONFIG)
    config["mode"] = "full"
    save_config(smoke_workspace, config)
    protocol_file = smoke_workspace / PROTOCOL
    protocol = load_document(protocol_file)
    protocol["configuration_sha256"] = sha256((smoke_workspace / CONFIG).read_bytes()).hexdigest()
    protocol_file.write_text(json.dumps(protocol), encoding="utf-8")

    git_dir = subprocess.check_output(
        ["git", "rev-parse", "--absolute-git-dir"], cwd=ROOT, encoding="utf-8"
    ).strip()
    env = {**os.environ, "GIT_DIR": git_dir, "GIT_WORK_TREE": str(smoke_workspace)}
    process = invoke(smoke_workspace, "dirty-protocol", env=env)
    assert process.returncode == 2, process.stdout
    assert "git" in process.stderr.lower() or "head" in process.stderr.lower()
    assert not (smoke_workspace / "experiments" / "runs" / "dirty-protocol").exists()
