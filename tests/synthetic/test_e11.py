import json
from fractions import Fraction
from pathlib import Path
from random import Random
from shutil import copyfile, rmtree
from statistics import fmean
from uuid import uuid4

import pytest
import yaml

from worldview.simulate import e06, e11
from worldview.simulate.__main__ import run_experiment
from worldview.simulate.e11 import (
    ObservedCell,
    _calibrate,
    _cell_rates,
    _chapman,
    _estimate,
    _evaluate,
    _panel,
    _primary,
    _share,
    _summary,
)
from worldview.simulate.poisson import poisson_sample


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def settings():
    path = ROOT / "configs/experiments/E11-observation-v0.1.0.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["mode"] = "smoke"
    config["split"] = {"train": {"first_seed": 140, "count": 6}, "holdout": {"first_seed": 240, "count": 8}}
    config["uncertainty"].update(bootstrap_seed=340, replicates=32)
    return config


def test_exact_equal_visible_poisson_laws_with_different_latent_totals():
    low = _cell_rates(50, Fraction(1, 5), Fraction(1, 5))
    high = _cell_rates(50, Fraction(4, 5), Fraction(4, 5))
    mixed = tuple(left + right for left, right in zip(low, high, strict=True))
    homogeneous = _cell_rates(Fraction(1250, 17), Fraction(17, 25), Fraction(17, 25))
    assert mixed[:3] == homogeneous[:3] == (16, 16, 34)
    assert sum(mixed) == 100
    assert sum(homogeneous) == Fraction(1250, 17)
    assert mixed[3] != homogeneous[3]

    # Это предел оценки по интенсивностям; оценка конечных счётчиков использует поправку Чепмена.
    only_a, only_b, both = mixed[:3]
    aggregated = (only_a + both) * (only_b + both) / both
    recovered = sum((a + ab) * (b + ab) / ab for a, b, ab, _ in (low, high))
    assert aggregated == Fraction(1250, 17)
    assert recovered == 100
    assert _share((100, aggregated)) == Fraction(25, 59)
    assert _share((100, recovered)) == Fraction(1, 2)


def test_generator_orders_phase_window_class_stratum_and_four_cells(settings, monkeypatch):
    parameters = dict(settings["parameters"], windows_per_phase=2)
    sampled_rates = []
    draws = []

    def spy(rate, rng):
        sampled_rates.append(rate)
        draws.append(rng.random())
        return len(draws)

    monkeypatch.setattr(e11, "poisson_sample", spy)
    observed, true_totals = _panel(parameters, "heterogeneous_sources", 377)
    before = [12.5] * 16
    after = [12.5] * 8 + [8, 8, 2, 32, 8, 8, 32, 2]
    assert sampled_rates == pytest.approx(before * 2 + after * 2)
    rng = Random(377)
    assert draws == [rng.random() for _ in range(64)]
    assert observed[0][0][0] == ObservedCell(1 + 17, 2 + 18, 3 + 19)
    assert observed[1][1][1] == ObservedCell(45 + 61, 46 + 62, 47 + 63)
    assert true_totals[0][0] == sum(range(1, 9)) + sum(range(17, 25))
    assert true_totals[1][1] == sum(range(41, 49)) + sum(range(57, 65))


def test_scenario_cell_changes_and_preperiod_pairing(settings):
    parameters = settings["parameters"]
    panels = {scenario: _panel(parameters, scenario, 487) for scenario in parameters["scenarios"]}
    reference, reference_truth = panels["stable"]
    for observations, truth in panels.values():
        assert observations[0] == reference[0]
        assert truth[0] == reference_truth[0]
    assert e11._scenario_rates(parameters, "coverage_change", 1, 1, 0) == pytest.approx((5, 20, 5, 20))
    assert e11._scenario_rates(parameters, "true_loss", 1, 1, 1) == pytest.approx((7.5,) * 4)
    assert e11._scenario_rates(parameters, "true_loss", 1, 0, 1) == pytest.approx((12.5,) * 4)
    assert e06._poisson_sample is poisson_sample


def test_estimation_only_observes_cells_and_single_calibrates_from_training_preperiod():
    before = ((ObservedCell(3, 5, 5), ObservedCell(2, 5, 5)),
              (ObservedCell(4, 0, 1), ObservedCell(2, 1, 2)))
    after = ((ObservedCell(2, 3, 9), ObservedCell(5, 1, 3)),
             (ObservedCell(1, 2, 3), ObservedCell(4, 2, 10)))
    hidden_after = tuple(tuple(ObservedCell(400, 0, 200) for _ in range(2)) for _ in range(2))
    calibration = _calibrate([(before, after), (before, hidden_after)])
    assert [item["coverage_a"] for item in calibration] == [0.5, 0.75]
    assert [item["seen_in_b"] for item in calibration] == [40, 8]
    assert [item["matched"] for item in calibration] == [20, 6]
    estimates = _estimate((before, after), [0.5, 0.75])
    assert estimates["SINGLE"]["class_totals_by_phase"][1] == pytest.approx([38, 18 / 0.75])
    assert estimates["POOLED"]["class_totals_by_phase"][1][1] == pytest.approx((18 + 1) * (17 + 1) / 14 - 1)
    assert estimates["STRAT"]["class_totals_by_phase"][1][1] == pytest.approx((4 + 1) * (5 + 1) / 4 - 1 + (14 + 1) * (12 + 1) / 11 - 1)
    low_truth = _evaluate(488, (before, after), ((100, 100), (100, 50)), [0.5, 0.75])
    high_truth = _evaluate(488, (before, after), ((100, 100), (100, 200)), [0.5, 0.75])
    for method in estimates:
        assert low_truth["methods"][method]["change"] == high_truth["methods"][method]["change"]
        assert low_truth["methods"][method]["bias"] != high_truth["methods"][method]["bias"]


def test_zero_overlap_propagates_through_family_without_dropping_panel(settings):
    some = ObservedCell(3, 3, 2)
    unmatched = ObservedCell(8, 5, 0)
    full = ((some, some), (some, some))
    partial = ((some, some), (some, unmatched))
    none_in_class = ((some, some), (unmatched, unmatched))
    assert _chapman(unmatched) is None
    assert _estimate((full, none_in_class), (0.5, 0.5))["POOLED"]["change"] is None
    assert _estimate((full, partial), (0.5, 0.5))["POOLED"]["change"] is not None
    assert _estimate((full, partial), (0.5, 0.5))["STRAT"]["change"] is None

    known = _evaluate(489, (full, full), ((20, 20), (20, 20)), (0.5, 0.5))
    unknown = _evaluate(490, (full, partial), ((20, 20), (20, 20)), (0.5, 0.5))
    result = _primary(settings, "stable", [known, unknown], [(0, 1)])["POOLED_to_STRAT_mae_gain"]
    assert result["holdout_panel_values"] == [0, None]
    assert result["estimate"] is result["interval"] is None
    assert result["units"] == 2
    assert result["undefined_seeds"] == [490]
    assert result["status"] == "non_identifiable"
    assert not result["passed"]
    assert _summary([known, unknown], "STRAT")["mae"] is None


def test_undefined_single_calibration_and_empty_composition(settings):
    empty = ObservedCell(0, 0, 0)
    unmatched = ObservedCell(1, 2, 0)
    phase = ((empty, empty), (unmatched, unmatched))
    calibration = _calibrate([(phase, phase)])
    assert [item["coverage_a"] for item in calibration] == [None, 0]
    assert _estimate((phase, phase), (None, 0))["SINGLE"]["change"] is None
    assert _estimate((( (empty, empty), (empty, empty) ),) * 2, (0.5, 0.5))["SINGLE"]["change"] is None
    assert _share((0, 0)) is None


@pytest.fixture
def workspace():
    folder = ROOT / "experiments" / "runs" / f"test-e11-{uuid4().hex}"
    folder.mkdir()
    try:
        yield folder
    finally:
        rmtree(folder)


def test_experiment_entry_point_records_five_primary_outcomes_and_observations(settings, workspace):
    for name in (
        "uv.lock", "hypotheses/protocols/E11-observation-v0.1.0.yaml",
        "docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml",
    ):
        copy = workspace / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / name, copy)

    config_path = workspace / "configs/experiments/E11-smoke.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    output = Path("experiments/runs/e11-smoke-test")
    manifest = run_experiment(config_path, output, root=workspace)
    assert manifest["experiment_id"] == "E11"
    assert manifest["seeds"] == [*range(140, 146), *range(240, 248), 340]
    assert manifest["deviations"]
    assert sorted(manifest["outputs"]) == ["results.json", "run.log"]
    result = json.loads((workspace / output / "results.json").read_text(encoding="utf-8"))
    cases = result["scenarios"]
    assert result["component"] == "observation"
    assert sum(len(case["primary"]) for case in cases.values()) == 5
    assert set(cases["true_loss"]["primary"]) == {"STRAT_change", "STRAT_bias"}
    assert cases["true_loss"]["primary"]["STRAT_change"]["expected_status"] == "negative"
    assert cases["true_loss"]["primary"]["STRAT_change"]["margin"] == 0.06
    assert cases["true_loss"]["primary"]["STRAT_bias"]["margin"] == 0.02
    for case in cases.values():
        panels = case["holdout_panels"]
        assert len(panels) == 8
        assert case["single_calibration"] == cases["stable"]["single_calibration"]
        for panel in panels:
            visible = panel["observed_cells_by_phase_class_stratum"]
            assert set(visible[0][0][0]) == {"only_a", "only_b", "both"}
            assert set(panel["methods"]) == {"SINGLE", "POOLED", "STRAT"}
        for contrast in case["primary"].values():
            assert contrast["level"] == pytest.approx(0.99)
            assert contrast["units"] == len(panels) == len(contrast["holdout_panel_values"])
            assert contrast["estimate"] == pytest.approx(fmean(contrast["holdout_panel_values"]))
            assert contrast["passed"] == (contrast["status"] == contrast["expected_status"])
    for scenario, before, after in (
        ("stable", "POOLED", "STRAT"), ("coverage_change", "SINGLE", "POOLED"),
        ("heterogeneous_sources", "POOLED", "STRAT"),
    ):
        case = cases[scenario]
        contrast = case["primary"][f"{before}_to_{after}_mae_gain"]
        assert contrast["holdout_panel_values"] == [
            panel["methods"][before]["absolute_error"] - panel["methods"][after]["absolute_error"]
            for panel in case["holdout_panels"]
        ]
