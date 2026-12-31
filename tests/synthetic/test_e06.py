import json
from dataclasses import replace
from fractions import Fraction
from itertools import product
from math import exp, log, log1p
from pathlib import Path
from random import Random
from shutil import copyfile, rmtree
from statistics import fmean
from uuid import uuid4

import pytest
import yaml

from worldview.simulate.__main__ import run_experiment
from worldview.simulate.e06 import (
    _CYCLES,
    Window,
    _branch_rows,
    _neighbors,
    _network_effect,
    _panel,
    _schedule,
    _transform,
)
from worldview.simulate.poisson import Observation, fit_poisson, predict_poisson


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def settings():
    path = ROOT / "configs/experiments/E06-v1.0.0.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["mode"] = "smoke"
    config["split"] = {"train": {"first_seed": 140, "count": 6}, "holdout": {"first_seed": 240, "count": 8}}
    config["uncertainty"].update(bootstrap_seed=340, replicates=32)
    return config


def test_block_schedule_uses_all_stimulus_draws_before_coverage(settings):
    parameters = settings["parameters"]
    windows = parameters["windows_per_panel"]
    rng = Random(389)
    phase_s, phase_p = rng.randrange(4), rng.randrange(4)
    shock = [rng.randrange(2) for _ in range((windows - 1 + phase_s) // 4 + 1)]
    coverage = [rng.randrange(2) for _ in range((windows - 1 + phase_p) // 4 + 1)]
    scenarios = parameters["scenarios"]
    varying = list(_schedule(parameters, scenarios["saturation"], Random(389)))
    hidden_s = list(_schedule(parameters, scenarios["coverage_change"], Random(389)))
    hidden_p = list(_schedule(parameters, scenarios["common_shock"], Random(389)))
    assert varying == [(shock[(t + phase_s) // 4], (0.25, 0.85)[coverage[(t + phase_p) // 4]]) for t in range(windows)]
    assert hidden_s == [(0, p) for _, p in varying]
    assert hidden_p == [(s, 0.8) for s, _ in varying]


def test_contact_mechanisms_and_isolated_branch(settings):
    parameters = settings["parameters"]
    past = (2, 4, 8, 16, 100)
    assert _network_effect(parameters, "none", 0, past) == 0
    assert _network_effect(parameters, "one_way", 1, past) == pytest.approx(0.65 * log(3))
    assert _network_effect(parameters, "one_way", 0, past) == 0
    assert _network_effect(parameters, "reciprocal", 1, past) == pytest.approx(0.24 * (log(3) + log(9)))
    assert _network_effect(parameters, "saturation", 1, past) == pytest.approx(1.1 * (2 / 4 - 8 / 10))
    for scenario in parameters["scenarios"].values():
        assert _network_effect(parameters, scenario["mechanism"], 4, past) == 0
    assert len({frozenset((i, j) for i in range(4) for j in _neighbors(cycle, i) if i < j) for cycle in _CYCLES}) == 3
    for cycle in _CYCLES:
        assert all(len(_neighbors(cycle, branch)) == 2 for branch in range(4))
        assert not _neighbors(cycle, 4)


def test_births_use_whole_previous_true_window_before_binomial_detection(settings, monkeypatch):
    from worldview.simulate import e06

    parameters = dict(settings["parameters"], windows_per_panel=2)
    scenario = parameters["scenarios"]["one_way"]
    rates = []

    def birth(rate, _rng):
        rates.append(rate)
        return len(rates)

    monkeypatch.setattr(e06, "_poisson_sample", birth)
    panel = _panel(parameters, scenario, 392)
    assert panel[0].true == (1, 2, 3, 4, 5)
    assert panel[1].true == (6, 7, 8, 9, 10)
    base = parameters["baseline"]
    shock_addition = parameters["shock_addition"]
    rng = Random(392 + 10_000_000)
    for index, window in enumerate(panel):
        expected = [b + s * window.stimulus for b, s in zip(base, shock_addition)]
        if index:
            expected[1] *= 2 ** 0.65
        assert rates[5 * index:5 * (index + 1)] == pytest.approx(expected)
        assert window.observed == tuple(sum(rng.random() < window.coverage for _ in range(count)) for count in window.true)


def test_design_uses_past_counts_and_current_offset_only():
    previous = Window(1, 0.25, (6, 8, 10, 12, 14), (1, 2, 3, 4, 5))
    current = Window(0, 0.85, (15, 16, 17, 18, 19), (9, 8, 7, 6, 5))
    future = Window(1, 0.4, (5, 5, 5, 5, 5), (1, 1, 1, 1, 1))
    panel = [previous, current, future]
    observed = list(_branch_rows(panel, 1, (0, 2), "LAG_LOG", "observed", True, 2))
    assert observed[0] == Observation((1, 0, log1p(8), log1p(4), log1p(12)), 8, log(0.85))
    assert observed[1].features[2] == log1p(8 / 0.85)
    assert len(observed) == 2

    updated = [previous, replace(current, true=(0,) * 5, observed=(0,) * 5), replace(future, observed=(0,) * 5)]
    changed = next(_branch_rows(updated, 1, (0, 2), "LAG_LOG", "observed", True, 2))
    assert changed.features == observed[0].features
    assert changed.count == 0

    full = next(_branch_rows(panel, 1, (0, 2), "LAG_SAT", "full_past", True, 2))
    assert full == Observation((1, 0, log1p(8), 6 / 8, 10 / 12), 8, log(0.85))
    hidden = next(_branch_rows(panel, 1, (0, 2), "LAG_SAT", "without_coverage", True, 2))
    assert hidden == Observation((1, 0, log1p(2), 1 / 3, 3 / 5), 8, 0.0)
    no_stimulus = next(_branch_rows(panel, 1, (), "BASE", "without_stimulus", False, 2))
    assert no_stimulus == Observation((1, log1p(8)), 8, log(0.85))


def test_exact_lag_covariance_due_to_common_factors():
    states = list(product(range(4), (0, 1), (0, 1)))
    for expected, conditional_means in (
        (Fraction(81, 200), ((Fraction(1, 2), Fraction(17, 10)), (Fraction(3, 4), Fraction(51, 20)))),
        (Fraction(9, 25), ((Fraction(8, 5), Fraction(14, 5)), (Fraction(12, 5), Fraction(4)))),
    ):
        left, right = conditional_means
        measures = [(left[initial], right[next_block if phase == 3 else initial]) for phase, initial, next_block in states]
        mean_left = sum(x for x, _ in measures) / len(states)
        mean_right = sum(y for _, y in measures) / len(states)
        assert sum((x - mean_left) * (y - mean_right) for x, y in measures) / len(states) == expected
        for pair in set(measures):
            conditioned = [item for item in measures if item == pair]
            assert sum((x - pair[0]) * (y - pair[1]) for x, y in conditioned) == 0


def test_poisson_offset_ridge_and_convergence():
    rows = [Observation((1, 0), 2, log(0.5)), Observation((1, 0), 3, log(0.75)),
            Observation((1, 1), 3, log(0.25)), Observation((1, 1), 6, log(0.5))]
    fitted = fit_poisson(rows, ridge=1e-6, gradient_tolerance=1e-10, max_iterations=30)
    assert fitted.coefficients == pytest.approx((log(4), log(3)), abs=1e-6)
    assert fitted.gradient_per_row <= 1e-10
    residuals = [row.count - predict_poisson(fitted.coefficients, row)[1] for row in rows]
    assert sum(residuals) == pytest.approx(0.0, abs=1e-9)
    assert sum(residuals[2:]) == pytest.approx(1e-6 * fitted.coefficients[1], abs=1e-9)
    with pytest.raises(ValueError, match="не сошлась"):
        fit_poisson(rows, ridge=1e-6, gradient_tolerance=1e-12, max_iterations=1)


@pytest.fixture
def workspace():
    folder = ROOT / "experiments" / "runs" / f"test-e06-{uuid4().hex}"
    folder.mkdir()
    try:
        yield folder
    finally:
        rmtree(folder)


def test_smoke_preserves_all_primary_and_diagnostic_evaluations(settings, workspace):
    for name in (
        "uv.lock", "hypotheses/protocols/E06-v1.0.0.yaml",
        "docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml",
    ):
        copy = workspace / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / name, copy)

    config_path = workspace / "configs/experiments/E06-smoke.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    output = Path("experiments/runs/e06-smoke-test")
    manifest = run_experiment(config_path, output, root=workspace)
    assert manifest["experiment_id"] == "E06"
    assert manifest["seeds"] == [*range(140, 146), *range(240, 248), 340]
    assert manifest["deviations"]
    assert sorted(manifest["outputs"]) == ["results.json", "run.log"]
    result = json.loads((workspace / output / "results.json").read_text(encoding="utf-8"))
    scenarios = result["scenarios"]
    assert sum(len(item["primary"]) for item in scenarios.values()) == 10
    assert set(scenarios["saturation"]["primary"]) == {"BASE_to_LAG_SAT", "LAG_LOG_to_LAG_SAT"}
    assert scenarios["saturation"]["primary"]["LAG_LOG_to_LAG_SAT"]["margin"] == 0.002
    for name, scenario in scenarios.items():
        channels = scenario["channels"]
        observed = channels["observed"]["models"]
        assert channels["full_past"]["observation"]["lag_source"] == "true"
        for contrast in scenario["primary"].values():
            before = observed[contrast["before"]]["holdout_panel_mean_log_scores"]
            after = observed[contrast["after"]]["holdout_panel_mean_log_scores"]
            assert len(before) == len(after) == contrast["units"] == 8
            assert contrast["estimate"] == pytest.approx(fmean(y - x for x, y in zip(before, after)))
            assert contrast["level"] == pytest.approx(1 - 0.05 / 10)
            assert contrast["passed"] == (contrast["status"] == contrast["expected_status"])
        for channel in channels.values():
            models = channel["models"]
            for model in ("LAG_LOG", "LAG_SAT"):
                assert models["BASE"]["branches"][4] == models[model]["branches"][4]
                effect = models[model]["branches"][0]["lag_effects"][0]
                delta = _transform(model, 3, 2) - _transform(model, 2, 2)
                assert effect["rate_multiplier_at_x2"] == pytest.approx(exp(effect["coefficient"] * delta))
            if name in {"independent", "coverage_change"}:
                assert "stimulus" not in models["BASE"]["branches"][0]["coefficients"]
    coverage = scenarios["coverage_change"]["channels"]["without_coverage"]
    assert coverage["observation"] == {"lag_source": "raw_observed", "offset": False, "stimulus": True}
    stimulus = scenarios["common_shock"]["channels"]["without_stimulus"]
    assert not stimulus["observation"]["stimulus"] and stimulus["observation"]["offset"]
    for hidden in (coverage, stimulus):
        assert {"BASE_to_LAG_LOG", "BASE_to_LAG_SAT"} <= hidden["diagnostic_contrasts"].keys()
    ranked = scenarios["reciprocal"]["topology_control"]["cycles_ranked_by_holdout_score"]
    assert {tuple(item["cycle"]) for item in ranked} == set(_CYCLES)
    assert sum(item["is_true_cycle"] for item in ranked) == 1
