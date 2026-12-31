import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from random import Random
from shutil import copyfile, rmtree
from statistics import fmean
from uuid import uuid4

import pytest
import yaml

from worldview.simulate.__main__ import run_experiment
from worldview.simulate.common import fit_ols
from worldview.simulate.e07 import (
    _PAIRS,
    _TRIPLES,
    WindowInputs,
    WindowResult,
    _exposures,
    _outcomes,
    _panel,
    _panel_brier,
    _panel_inputs,
    run,
)


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def settings():
    path = ROOT / "configs/experiments/E07-v1.0.0.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["mode"] = "smoke"
    config["parameters"].update(windows_per_panel=8, trials_per_window=4)
    config["split"] = {"train": {"first_seed": 100, "count": 5}, "holdout": {"first_seed": 200, "count": 4}}
    config["uncertainty"].update(bootstrap_seed=300, replicates=32)
    return config


def test_exact_age_controls_at_equal_preservation_and_use(settings):
    half_lives = settings["parameters"]["half_lives"]
    young = _exposures(4, True, half_lives)
    old = _exposures(8, True, half_lives)
    assert young == {"short": Fraction(1, 16), "long": Fraction(1, 2), "mixed": Fraction(9, 32)}
    assert old == {"short": Fraction(1, 256), "long": Fraction(1, 4), "mixed": Fraction(65, 512)}
    assert Fraction(young["short"]) / Fraction(old["short"]) == 16
    assert Fraction(young["mixed"]) / Fraction(old["mixed"]) == Fraction(144, 65)
    assert _exposures(4, False, half_lives) == _exposures(8, False, half_lives) == dict.fromkeys(young, 0)


def test_same_fixed_contact_prefixes_and_noise_streams(settings):
    parameters = settings["parameters"]
    seed = 137
    inputs = _panel_inputs(parameters, seed)
    features, responses = Random(seed), Random(seed + 10_000_000)
    assert len(set(_PAIRS)) == 6 and len(set(_TRIPLES)) == 4
    assert all(len(set(group)) == len(group) and min(group) >= 0 and max(group) < 12 for group in (*_PAIRS, *_TRIPLES))
    for window in inputs:
        assert window.pairs == _PAIRS[:features.randint(0, 6)]
        assert window.triples == _TRIPLES[:features.randint(0, 4)]
        assert window.coverage == features.random()
        assert window.age == features.choice([1, 2, 4, 8])
        assert (window.access_draw, window.use_draw, window.detection_draw) == tuple(features.random() for _ in range(3))
        assert window.response_draws == tuple(tuple(responses.random() for _ in range(3)) for _ in range(4))

    baseline = _panel(parameters, "no_memory", inputs)
    biased = _panel(parameters, "preservation_bias", inputs)
    assert any(window.predictors["mixed"] > 0 for window in baseline)
    assert any(base.predictors["detected"] != other.predictors["detected"] for base, other in zip(baseline, biased))
    for scenario in parameters["scenarios"]:
        for index, (window, row) in enumerate(zip(inputs, _panel(parameters, scenario, inputs))):
            assert row.predictors["pair"] == len(window.pairs) / 6
            assert row.predictors["multi"] == len(window.triples) / 4
            assert row.predictors["coverage"] == window.coverage
            assert row.predictors["demographic"] == row.predictors["calendar"] == index / (len(inputs) - 1)
            assert row.age == window.age
    for base, other in zip(baseline, biased):
        assert (base.retained, base.established, base.stable_new) == (other.retained, other.established, other.stable_new)
    for window in _panel(parameters, "access_without_use", inputs):
        assert not window.predictors["used"]
        assert all(window.predictors[name] == 0 for name in ("short", "long", "mixed"))


def test_access_loss_masks_and_restores_base_rule(settings):
    parameters = settings["parameters"]
    window = WindowInputs((), (), 0.9, 4, 0.7, 0.6, 0.2, ((0.46, 0.34, 0.7),))
    inputs = [window] * 8
    inputs[0] = replace(window, access_draw=0.8)
    inputs[-1] = replace(window, use_draw=0.75)
    baseline = _panel(parameters, "mixed_memory", inputs)
    loss = _panel(parameters, "access_loss", inputs)
    for index, (base, other) in enumerate(zip(baseline, loss)):
        if 2 <= index < 5:
            assert base.accessible and base.predictors["used"]
            assert not other.accessible and not other.predictors["used"]
            assert all(other.predictors[name] == 0 for name in ("short", "long", "mixed"))
            assert base.predictors["detected"] == other.predictors["detected"]
            assert (base.retained, base.established, base.stable_new) == (1, 1, 1)
            assert (other.retained, other.established, other.stable_new) == (0, 0, 0)
        else:
            assert other == base
    assert not loss[0].accessible and not loss[0].predictors["used"]
    assert loss[-1].accessible and not loss[-1].predictors["used"]


def test_establishment_and_next_step_repeat_are_separate():
    draws = ((0.9, 0.9, 0.0), (0.0, 0.0, 0.8), (0.9, 0.0, 0.79))
    row = dict.fromkeys(("pair", "multi", "coverage", "calendar"), 0)
    assert _outcomes(draws, row, 0) == (1, 2, 1)


def test_ols_skips_rank_deficiency_and_brier_uses_clipped_probabilities():
    rows = [{"intercept": 1, "x": x, "duplicate": 2 * x, "zero": 0} for x in (-1, 0, 1)]
    model, dropped = fit_ols(rows, [-1.0, 0.5, 2.0], tuple(rows[0]), 1e-10)
    assert model == pytest.approx({"intercept": 0.5, "x": 1.5})
    assert dropped == ["duplicate", "zero"]
    panel = [WindowResult(row, 4, True, count, 0, 0) for row, count in zip(rows, (1, 1, 3))]
    # Three equally weighted four-trial windows, with forecasts clipped to 0, 1/2 and 1.
    assert _panel_brier(model, panel, "retained", 4) == pytest.approx(0.25)


def test_small_run_retains_all_models_and_paired_held_out_values(settings):
    result = run(settings, {})
    assert result == run(settings, {})
    assert result["train_seeds"] == list(range(100, 105))
    assert result["holdout_seeds"] == list(range(200, 204))
    assert set(result["scenarios"]) == set(settings["parameters"]["scenarios"])
    for name, scenario in result["scenarios"].items():
        secondary = scenario["secondary_holdout"]
        assert secondary["objects"]["preserved"] == 4 * 8
        assert secondary["trials"] == 4 * 8 * 4
        assert secondary["stable_new"] <= secondary["established"]
        assert set(scenario["outcomes"]) == {"retained", "stable_new"}
        for outcome_name, outcome in scenario["outcomes"].items():
            primary = outcome["primary"]
            models = outcome["models"]
            assert set(models) == {
                "C", "CT", "CTA", "CTU", "SHORT", "LONG", "MIXED",
                "CT_without_coverage", "CTA_without_coverage",
            }
            assert "demographic" not in models["C"]["coefficients"]
            assert "demographic" in models["CT"]["coefficients"]
            assert primary["level"] == pytest.approx(1 - 0.05 / 14)
            assert primary["after"] == settings["parameters"]["scenarios"][name]["contrast"].upper()
            scores = models["CTU"]["holdout_panel_brier"]
            alternative_scores = models[primary["after"]]["holdout_panel_brier"]
            assert len(scores) == len(alternative_scores) == len(result["holdout_seeds"])
            assert primary["estimate"] == pytest.approx(fmean(before - after for before, after in zip(scores, alternative_scores)))
            diagnostics = outcome["diagnostics"]
            assert diagnostics["CT_to_CTA"]["level"] == 0.95
            assert diagnostics["CTA_to_CTU"]["before"] == "CTA"
            assert secondary["W"][outcome_name] == secondary[outcome_name] / secondary["trials"]
            baseline = result["scenarios"]["no_memory"]["secondary_holdout"]["W"][outcome_name]
            assert secondary["W_delta_vs_no_memory"][outcome_name]["estimate"] == pytest.approx(
                secondary["W"][outcome_name] - baseline,
            )
    control = result["scenarios"]["access_without_use"]
    assert control["secondary_holdout"]["mean_used_age"] is None
    assert control["secondary_holdout"]["mean_age_at_repeat_with_use"] is None
    for outcome in control["outcomes"].values():
        assert outcome["models"]["MIXED"]["dropped_columns"] == ["used", "mixed"]
        assert not outcome["primary"]["kernel_identifiable"]
        assert outcome["primary"]["interval"] == [0, 0]
        assert outcome["primary"]["passed"]
    phases = result["scenarios"]["access_loss"]["secondary_holdout"]["access_loss_phases"]
    assert [phases[name]["windows"] for name in ("before", "during", "after")] == [8, 12, 12]
    assert phases["during"]["mean_exposures"] == {"short": 0, "long": 0, "mixed": 0}


@pytest.fixture
def smoke_workspace():
    workspace = ROOT / "experiments" / "runs" / f"test-e07-{uuid4().hex}"
    workspace.mkdir()
    try:
        yield workspace
    finally:
        rmtree(workspace)


def test_smoke_uses_experiment_entry_point(settings, smoke_workspace):
    for name in (
        "uv.lock", "hypotheses/protocols/E07-v1.0.0.yaml",
        "docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml",
    ):
        target = smoke_workspace / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / name, target)

    config_path = smoke_workspace / "configs/experiments/E07-smoke.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    output = Path("experiments/runs/e07-smoke-test")
    manifest = run_experiment(config_path, output, root=smoke_workspace)
    assert manifest["experiment_id"] == "E07"
    assert manifest["deviations"]
    assert sorted(manifest["outputs"]) == ["results.json", "run.log"]
    result = json.loads((smoke_workspace / output / "results.json").read_text(encoding="utf-8"))
    assert result["data_kind"] == "synthetic"
    assert result["evidence_level"] == "B"
    assert result["mode"] == "smoke"
