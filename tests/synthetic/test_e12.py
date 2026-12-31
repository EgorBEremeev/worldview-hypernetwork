import json
from math import exp, expm1, log1p
from pathlib import Path
from random import Random
from shutil import copyfile, rmtree
from statistics import fmean
from uuid import uuid4

import pytest
import yaml

from worldview.simulate.e12 import (
    Cell,
    Counts,
    Shape,
    _analytic_controls,
    _brier,
    _cells,
    _exp_threshold,
    _fit_channel,
    _fit_grid,
    _panel,
    _rat_threshold,
    _shape_grid,
)
from worldview.simulate.__main__ import run_experiment


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def settings():
    path = ROOT / "configs/experiments/E12-v1.0.0.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["mode"] = "smoke"
    config["split"]["train"].update(first_seed=140, count=6)
    config["split"]["holdout"].update(first_seed=240, count=8)
    config["uncertainty"].update(bootstrap_seed=340, replicates=32)
    return config


def test_exact_boundary_and_continuous_regions(settings):
    parameters = settings["parameters"]
    control = _analytic_controls(parameters)
    assert control["monotone_profiles_strictly_increasing_for_positive_amplitude"]
    assert control["exponential_region_from_card"]["interior_throughout"]
    assert control["rational_region_from_card"]["interior_throughout"]
    assert control["exponential_region_from_card"]["threshold_range"] == pytest.approx((0.22050, 0.55536), abs=1e-5)
    boundary = control["boundary_b_0_45"]
    assert [row["interior"] for row in boundary] == [False, True, True]
    assert boundary[0]["stationary_eta"] > 1
    assert all(0 < row["stationary_eta"] < 1 for row in boundary[1:])
    for d in parameters["diversities"]:
        k = d * parameters["true_kappa"]
        assert not Shape("HUMP_EXP", (parameters["true_kappa"], _exp_threshold(k))).interior(d)
        assert not Shape("HUMP_RAT", (parameters["true_kappa"], 2.2, _rat_threshold(k, 2.2))).interior(d)


def test_internal_heights_and_joint_grid_only_include_peaks_at_every_diversity(settings):
    parameters = settings["parameters"]
    diversities = parameters["diversities"]
    shapes, audit = _shape_grid(parameters)
    assert audit["HUMP_EXP"]["candidates"] == 7 * 8
    assert audit["HUMP_RAT"]["candidates"] == 7 * 5 * 6
    assert audit["HUMP_EXP"]["excluded"] > 0
    assert audit["HUMP_RAT"]["excluded"] > 0
    assert Shape("HUMP_EXP", (1.8, 0.45)) not in shapes["HUMP_EXP"]
    assert Shape("HUMP_EXP", (1.8, 0.9)) in shapes["HUMP_EXP"]
    for family in ("HUMP_EXP", "HUMP_RAT"):
        for shape in shapes[family]:
            for d in diversities:
                assert shape.interior(d)
                eta = shape.maximizer(d)
                peak = shape.value(eta, d, max(diversities))
                assert 0 < eta < 1
                assert peak > max(shape.value(0.0, d, max(diversities)), shape.value(1.0, d, max(diversities)))
                k = shape.parameters[0] * d
                if family == "HUMP_EXP":
                    assert eta == pytest.approx(log1p(k / shape.parameters[1]) / k)
                else:
                    _, c, q = shape.parameters
                    assert k * (1 + c * eta) == pytest.approx(q * c * expm1(k * eta), rel=1e-12)
    for shape in (*shapes["LINEAR"], *shapes["SATURATION"]):
        for d in diversities:
            values = [shape.value(eta / 10, d, max(diversities)) for eta in range(11)]
            assert all(x < y for x, y in zip(values, values[1:]))
            assert shape.maximizer(d) == 1


def test_panel_draws_follow_cell_and_trial_order_even_at_zero_birth(settings):
    parameters = settings["parameters"]
    scenario = parameters["scenarios"]["exponential_moderate"]
    cells = _cells(parameters, scenario, [0.0, 0.2, 1.0])
    assert [(cell.diversity, cell.eta) for cell in cells] == [
        (d, eta) for d in (0.6, 1.0, 1.4) for eta in (0.0, 0.2, 1.0)
    ]
    actual = _panel(parameters, scenario, cells, 587)
    rng = Random(587)
    expected = []
    for cell in cells:
        born_limit = 1 - exp(-1.8 * cell.diversity * cell.eta)
        survival_limit = exp(-0.9 * cell.eta)
        outcomes = [
            (rng.random() < born_limit, rng.random() < survival_limit, rng.random() < 0.8)
            for _ in range(256)
        ]
        expected.append(Counts(
            sum(a for a, _, _ in outcomes),
            sum(a and b for a, b, _ in outcomes),
            sum(a and b and c for a, b, c in outcomes),
        ))
    assert actual == expected
    assert [actual[i] for i in range(0, len(cells), 3)] == [Counts(0, 0, 0)] * 3


def test_preservation_bias_reuses_latent_and_detection_draws(settings):
    parameters = settings["parameters"]
    scenarios = parameters["scenarios"]
    etas = settings["split"]["holdout"]["eta"]
    standard_cells = _cells(parameters, scenarios["saturation"], etas)
    biased_cells = _cells(parameters, scenarios["preservation_bias"], etas)
    standard = _panel(parameters, scenarios["saturation"], standard_cells, 687)
    biased = _panel(parameters, scenarios["preservation_bias"], biased_cells, 687)
    assert [(x.born, x.stable) for x in standard] == [(x.born, x.stable) for x in biased]
    assert all(x.observed >= y.observed for x, y in zip(standard, biased, strict=True))
    assert any(x.observed > y.observed for x, y in zip(standard, biased, strict=True))


def test_amplitude_is_no_intercept_ols_and_minimum_ties_preserve_order(settings):
    parameters = settings["parameters"]
    shapes, _ = _shape_grid(parameters)
    cells = [Cell(0.25, 1.4, 0.8), Cell(1.0, 1.4, 0.4)]
    fits = _fit_grid(shapes, cells, [0.2, 0.3], 1.4, None)
    a = (0.2 * 0.2 + 0.4 * 0.3) / (0.2 ** 2 + 0.4 ** 2)
    assert fits["LINEAR"].amplitude == pytest.approx(a)
    assert fits["LINEAR"].train_brier == pytest.approx(fmean((_brier(a * 0.2, 0.2), _brier(a * 0.4, 0.3))))
    assert _fit_grid(shapes, cells, [1.0, 1.0], 1.4, None)["LINEAR"].amplitude == 1.0

    grids = settings["split"]
    scenario = parameters["scenarios"]["saturation"]
    train_cells = _cells(parameters, scenario, grids["train"]["eta"])
    holdout_cells = _cells(parameters, scenario, grids["holdout"]["eta"])
    empty_train = [[Counts(0, 0, 0)] * len(train_cells)]
    empty_held = [[Counts(0, 0, 0)] * len(holdout_cells)]
    positive_held = [[Counts(256, 256, 256)] * len(holdout_cells)]
    left = _fit_channel(settings, shapes, train_cells, empty_train, holdout_cells, empty_held)
    right = _fit_channel(settings, shapes, train_cells, empty_train, holdout_cells, positive_held)
    assert left["train_selected_families"] == right["train_selected_families"] == {
        "MONOTONE": "LINEAR", "HUMP": "HUMP_EXP",
    }
    for family in shapes:
        assert left["models"][family]["amplitude"] == right["models"][family]["amplitude"] == 0
        assert tuple(left["models"][family]["parameters"].values()) == shapes[family][0].parameters
        assert left["models"][family]["holdout_panel_brier"] == [0]
        assert right["models"][family]["holdout_panel_brier"] == [1]


@pytest.fixture
def workspace():
    folder = ROOT / "experiments" / "runs" / f"test-e12-{uuid4().hex}"
    folder.mkdir()
    try:
        yield folder
    finally:
        rmtree(folder)


def test_experiment_entry_point_records_six_primary_outcomes_and_unchanged_observations(settings, workspace):
    for name in (
        "uv.lock", "hypotheses/protocols/E12-v1.0.0.yaml",
        "docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml",
    ):
        copy = workspace / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / name, copy)

    config_path = workspace / "configs/experiments/E12-smoke.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    output = Path("experiments/runs/e12-smoke-test")
    manifest = run_experiment(config_path, output, root=workspace)
    assert manifest["experiment_id"] == "E12"
    assert manifest["seeds"] == [*range(140, 146), *range(240, 248), 340]
    assert manifest["deviations"]
    assert sorted(manifest["outputs"]) == ["results.json", "run.log"]
    result = json.loads((workspace / output / "results.json").read_text(encoding="utf-8"))
    cases = result["scenarios"]
    assert len(cases) == 6
    for case in cases.values():
        models = case["known_coverage"]["models"]
        primary = case["primary"]
        assert set(models) == {"LINEAR", "SATURATION", "HUMP_EXP", "HUMP_RAT"}
        assert primary["level"] == pytest.approx(1 - 0.05 / 6)
        assert primary["units"] == 8
        assert primary["passed"] == (primary["status"] == primary["expected_status"])
        before = models[primary["before"]]["holdout_panel_brier"]
        after = models[primary["after"]]["holdout_panel_brier"]
        assert primary["holdout_panel_gains"] == [left - right for left, right in zip(before, after)]
        assert primary["estimate"] == pytest.approx(fmean(primary["holdout_panel_gains"]))
        assert len(case["train_cells"]) == 3 * 11
        assert len(case["holdout_cells"]) == 3 * 12

    baseline, bias = cases["saturation"], cases["preservation_bias"]
    for standard, biased in zip(baseline["holdout_cells"], bias["holdout_cells"]):
        assert standard["mean_stable_share"] == biased["mean_stable_share"]
        assert standard["mean_observed_share"] >= biased["mean_observed_share"]
    assert all(peak["eta"] == 1 for peak in bias["true_stable_peaks"])
    assert all(peak["eta"] < 1 for peak in bias["true_observed_peaks"])
    diagnostic = bias["diagnostic_assumed_constant_coverage"]
    assert diagnostic["assumed_detection"] == 0.8
    assert diagnostic["contrast"]["level"] == 0.95
    for channel in (bias["known_coverage"], diagnostic):
        for model in channel["models"].values():
            expected = fmean(
                _brier(p, cell["mean_observed_share"])
                for p, cell in zip(model["holdout_cell_predicted_observed_probability"], bias["holdout_cells"])
            )
            assert model["mean_holdout_brier"] == pytest.approx(expected)
