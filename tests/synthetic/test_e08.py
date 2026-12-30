from pathlib import Path
from statistics import fmean

import pytest
import yaml

from worldview.core.time import ClockSample, integrate_clock
from worldview.simulate.e08 import _clock_increments, _fit_ols, _panel, run


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def settings():
    path = ROOT / "configs/experiments/E08-v1.0.0.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["split"]["train"]["count"] = 6
    config["split"]["holdout"]["count"] = 5
    config["uncertainty"]["replicates"] = 50
    return config


def test_constant_window_clock_matches_core_and_distinguishes_normalizations():
    duration, population, flow, kstar, reference = 1.25, 300, 240, 2.0, 200
    demographic, pair_per_person, pair_total = _clock_increments(
        duration, population, flow, kstar, reference,
    )
    integrated = integrate_clock(
        (ClockSample(0, population, flow), ClockSample(duration, population, flow)),
        kstar,
    )
    reference_flow_as_rate = integrate_clock(
        (ClockSample(0, reference, flow), ClockSample(duration, reference, flow)),
        kstar,
    )
    assert demographic == pytest.approx(integrated.population_time / reference)
    assert pair_per_person == pytest.approx(integrated.theta)
    assert pair_total == pytest.approx(reference_flow_as_rate.theta)
    assert pair_per_person != pair_total


def test_generator_preserves_common_predictors_and_noise_across_scenarios(settings):
    parameters = settings["parameters"]
    seed = settings["split"]["train"]["first_seed"]
    calendar, baseline = _panel(parameters, "calendar", seed)
    crisis, with_crisis = _panel(parameters, "crisis", seed)
    collinear, with_pair = _panel(parameters, "collinear", seed)
    source_bias, with_coverage = _panel(parameters, "source_bias", seed)

    assert crisis == calendar
    assert len({row["region"] for row in calendar}) == 1
    assert with_coverage == baseline
    assert any(row["disruption"] == 0 for row in calendar)
    assert any(row["disruption"] > 0 for row in calendar)
    for index, row in enumerate(calendar):
        duration = row["calendar"]
        memory = row["memory"] / duration
        previous = calendar[index - 1]["memory"] / calendar[index - 1]["calendar"] if index else 0.5
        assert 0.55 * previous <= memory <= 0.55 * previous + 0.45
        assert with_crisis[index] == pytest.approx(baseline[index] - parameters["signal"] * row["disruption"])
        assert with_pair[index] == pytest.approx(baseline[index] + parameters["signal"] * row["pair_per_person"])
        assert collinear[index]["heterogeneity"] == 0.5 * row["pair_per_person"]
        ordinary_intensity = row["pair_per_person"] / duration
        assert source_bias[index]["pair_per_person"] == pytest.approx(
            duration * (0.2 + 1.6 * row["coverage"] + 0.2 * ordinary_intensity)
        )


def test_ols_recovers_coefficients_at_separated_scales_and_marks_train_dependence():
    rows = [
        {"intercept": 1, "tiny": 1e-8 * x, "large": 1e8 * y, "duplicate": 32 * x, "zero": 0}
        for x, y in ((-3, 5), (1, 2), (5, -4), (6, 8))
    ]
    outcomes = [0.75 + 3e8 * row["tiny"] - 4e-8 * row["large"] for row in rows]
    coefficients, dropped = _fit_ols(rows, outcomes, list(rows[0]), 1e-10)
    assert coefficients == pytest.approx({"intercept": 0.75, "tiny": 3e8, "large": -4e-8}, rel=1e-13)
    assert dropped == ["duplicate", "zero"]


def test_small_run_preserves_models_panel_metrics_and_factual_checks(settings):
    settings["parameters"]["noise_sd"] = 0.0
    result = run(settings, {})
    assert result == run(settings, {})
    assert result["passed"]
    assert set(result["scenarios"]) == set(settings["parameters"]["scenarios"])
    assert set(result["train_seeds"]).isdisjoint(result["holdout_seeds"])

    for scenario in result["scenarios"].values():
        assert scenario["selected_model"] == scenario["expected_model"]
        assert scenario["passed"]
        assert set(scenario["models"]) == {
            "M0", "M1", "M2", "M3", "M4", "M5", "M6", "M2_per_person", "M2_total",
        }
        for model in scenario["models"].values():
            assert len(model["holdout_panel_rmse"]) == len(result["holdout_seeds"])
            assert model["mean_holdout_rmse"] == fmean(model["holdout_panel_rmse"])

    dependent = result["scenarios"]["collinear"]
    assert dependent["models"]["M3"]["dropped_columns"] == ["heterogeneity"]
    assert dependent["models"]["M3"]["holdout_panel_rmse"] == dependent["models"]["M2"]["holdout_panel_rmse"]
    assert dependent["contrasts"]["M2_to_M3"]["interval"] == [0, 0]
    assert "heterogeneity" not in dependent["models"]["M3"]["coefficients"]
    for scenario, correct, other in (
        ("pair_per_person", "M2_per_person", "M2_total"),
        ("pair_total", "M2_total", "M2_per_person"),
    ):
        scores = result["scenarios"][scenario]["models"]
        assert scores[correct]["mean_holdout_rmse"] < 1e-12
        assert scores[other]["mean_holdout_rmse"] > 0.025

    crisis = result["scenarios"]["crisis"]
    assert crisis["models"]["M6"]["coefficients"]["disruption"] == pytest.approx(-0.9)
    contrast = crisis["contrasts"]["M5_to_M6"]
    paired_differences = [
        left - right for left, right in zip(
            crisis["models"]["M5"]["holdout_panel_rmse"],
            crisis["models"]["M6"]["holdout_panel_rmse"],
        )
    ]
    assert contrast["estimate"] == pytest.approx(fmean(paired_differences))
    assert contrast["units"] == len(result["holdout_seeds"])
    assert contrast["interval"][0] > contrast["margin"]


def test_failed_recovery_is_retained(settings):
    settings["parameters"]["scenarios"] = {"pair_total": "M2"}
    settings["parameters"]["signal"] = 0.0
    settings["parameters"]["noise_sd"] = 0.0
    result = run(settings, {})
    scenario = result["scenarios"]["pair_total"]
    assert scenario["selected_model"] == "M0"
    assert scenario["expected_model"] == "M2"
    assert not scenario["passed"]
    assert not result["passed"]


def test_overlapping_seeds_and_nonfinite_inputs_are_rejected(settings):
    settings["split"]["holdout"]["first_seed"] = settings["split"]["train"]["first_seed"] + 1
    with pytest.raises(ValueError, match="disjoint"):
        run(settings, {})
    settings["parameters"]["noise_sd"] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        run(settings, {})
