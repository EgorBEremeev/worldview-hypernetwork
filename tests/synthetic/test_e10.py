import json
from fractions import Fraction
from math import log
from pathlib import Path
from random import Random
from shutil import copyfile, rmtree
from statistics import fmean
from uuid import uuid4

import pytest
import yaml

from worldview.simulate.__main__ import run_experiment
from worldview.simulate.e10 import (
    CompositionChange,
    Panel,
    Witnesses,
    _change,
    _composition_changes,
    _exposures,
    _normalize,
    _observe,
    _paired_changes,
    _panel,
    _schedule,
    _transitions,
)


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def settings():
    path = ROOT / "configs/experiments/E10-v1.0.0.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["mode"] = "smoke"
    config["parameters"].update(witness_trials=24)
    config["split"] = {"train": {"first_seed": 140, "count": 6}, "holdout": {"first_seed": 240, "count": 8}}
    config["uncertainty"].update(bootstrap_seed=340, replicates=32)
    return config


def test_schedule_and_structural_indices_follow_frozen_order(settings):
    parameters = settings["parameters"]
    rng = Random(2472)
    start, duration = rng.randint(8, 14), rng.randint(6, 9)
    amplitude, N0 = rng.uniform(0.7, 1.0), rng.randint(90, 150)
    contacts = tuple((rng.randint(10, 20), rng.randint(3, 8)) for _ in range(parameters["windows_per_panel"]))
    schedule = _schedule(parameters, 2472)
    assert (schedule.start, schedule.end, schedule.amplitude, schedule.population, schedule.contacts) == (
        start, start + duration, amplitude, N0, contacts,
    )
    scenarios = parameters["scenarios"]
    common = list(_exposures(parameters, scenarios["common_shock"], schedule))
    fast = list(_exposures(parameters, scenarios["link_loss_constant_N"], schedule))
    slow = list(_exposures(parameters, scenarios["link_loss_long_memory"], schedule))
    preserved = list(_exposures(parameters, scenarios["N_loss_memory_preserved"], schedule))
    lost = list(_exposures(parameters, scenarios["N_loss_memory_lost"], schedule))
    institution = list(_exposures(parameters, scenarios["institutional_change"], schedule))
    j = 0.75 * amplitude
    n = 0.40 * amplitude
    for i, window in enumerate(common):
        assert window.L == window.P == window.I == 0.0
        assert window.stimulus == (0.04 * amplitude if schedule.start <= i < schedule.end else 0)
        assert window.population == fast[i].population == slow[i].population == N0
        assert fast[i].pair == slow[i].pair
        assert preserved[i].population == lost[i].population
        assert preserved[i].P == 0
        assert institution[i].I == (amplitude if i >= start else 0.0)
    assert fast[start].pair == pytest.approx(contacts[start][0] + 4 * (1 - j))
    assert fast[start].M == 0.35
    assert fast[start].L == pytest.approx(0.5 * j * (1 - 0.8 * 0.35))
    assert slow[start].M == 0.88
    assert slow[start].L == pytest.approx(0.5 * j * (1 - 0.8 * 0.88))
    assert lost[start].population == pytest.approx(N0 * (1 - n))
    assert lost[start].P == pytest.approx(0.5 * n * (1 - 0.35))
    assert fast[schedule.end].M == pytest.approx(0.35 * fast[schedule.end - 1].M + 0.65)
    assert fast[schedule.end].access == 1
    assert fast[schedule.end].L < fast[schedule.end - 1].L


def test_source_loss_changes_only_detection_and_uses_same_latent_draws(settings):
    parameters = settings["parameters"]
    parameters["witness_trials"] = 512
    scenarios = parameters["scenarios"]
    common = _panel(parameters, scenarios["common_shock"], 389)
    loss = _panel(parameters, scenarios["source_loss"], 389)
    assert common.schedule == loss.schedule
    assert common.exposures == loss.exposures
    _, response = _transitions(loss)
    assert len(response) == len(loss.exposures) - 1
    for i, (standard, reduced) in enumerate(zip(common.witnesses, loss.witnesses)):
        assert standard.generated == reduced.generated
        if common.schedule.start <= i < common.schedule.end:
            assert standard.detected[:2] == reduced.detected[:2]
            assert all(a > b for a, b in zip(standard.detected[2:], reduced.detected[2:]))
            assert reduced.component_estimates[2] == reduced.detected[2] / (512 * 0.28)
        else:
            assert standard == reduced
    assert _composition_changes(common)["latent"] == _composition_changes(loss)["latent"]


def test_inverse_cdf_draw_order_and_component_estimates_are_not_renormalized():
    class Draws:
        random = iter((0.05, 0.9, 0.25, 0.1, 0.70, 0.1, 0.99, 0.3)).__next__

    witnessed = _observe((0.25,) * 4, (0.85, 0.85, 0.28, 0.28), 4, Draws())
    assert witnessed.generated == (1, 1, 1, 1)
    assert witnessed.detected == (0, 1, 1, 0)
    assert witnessed.component_estimates == (0, 1 / (4 * 0.85), 1 / (4 * 0.28), 0)
    assert sum(witnessed.component_estimates) != pytest.approx(1)


def test_transition_predictors_use_current_exposures_and_signed_index_changes(settings):
    parameters = settings["parameters"]
    panel = _panel(parameters, parameters["scenarios"]["link_loss_constant_N"], 489)
    rows, responses = _transitions(panel)
    start, end = panel.schedule.start, panel.schedule.end
    assert len(rows) == len(responses) == parameters["windows_per_panel"] - 1
    current = panel.exposures[start]
    assert rows[start - 1] == {
        "intercept": 1.0, "population": current.population / 120, "pair": current.pair / 24,
        "multi": current.multi / 8, "stimulus_change": current.stimulus,
        "L_increase": current.L, "L_decrease": 0.0,
        "P_increase": 0.0, "P_decrease": 0.0, "I_increase": 0.0, "I_decrease": 0.0,
    }
    assert rows[end - 1]["L_increase"] == 0
    assert rows[end - 1]["L_decrease"] == panel.exposures[end - 1].L - panel.exposures[end].L
    assert responses[0] == tuple(
        new - old for old, new in zip(panel.witnesses[0].component_estimates, panel.witnesses[1].component_estimates)
    )


def test_exact_observed_tv_and_entropy_under_indistinguishable_poisson_means():
    before = (Fraction(100),) * 4
    reduction = (1, 1, Fraction(1, 4), Fraction(1, 4))
    source_loss = tuple(rate * probability for rate, probability in zip(before, reduction))
    true_loss = (Fraction(100), Fraction(100), Fraction(25), Fraction(25))
    assert source_loss == true_loss
    raw = _change(_normalize(before), _normalize(source_loss))
    assert raw.tv == pytest.approx(0.3)
    assert raw.share_change == (Fraction(3, 20), Fraction(3, 20), Fraction(-3, 20), Fraction(-3, 20))
    assert raw.entropy - log(4) == pytest.approx(-0.192744757, abs=1e-9)
    recovered = tuple(observed / probability for observed, probability in zip(source_loss, reduction))
    assert recovered == before
    assert _change(_normalize(before), _normalize(recovered)).tv == 0


def test_missing_normalization_preserves_primary_zeros_and_joint_denominator(settings):
    parameters = settings["parameters"]
    sampled = _panel(parameters, parameters["scenarios"]["common_shock"], 589)
    zeros = Witnesses((0, 1, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0))
    panel = Panel(sampled.schedule, sampled.exposures, (sampled.witnesses[0], zeros, *sampled.witnesses[2:]))
    changes = _composition_changes(panel)
    for channel in ("raw", "corrected"):
        assert changes[channel][1] == CompositionChange(None, None, None)
        assert changes[channel][2].entropy is not None
        assert changes[channel][2].tv is None
    _, response = _transitions(panel)
    assert response[0] == tuple(-estimate for estimate in sampled.witnesses[0].component_estimates)

    common = [CompositionChange(1.0, 0.05, (0.05, -0.05, 0, 0)), CompositionChange(1.0, 0.05, (0, 0, 0, 0))]
    case = [CompositionChange(0.94, 0.08, (0.08, -0.08, 0, 0)), CompositionChange(0.5, None, None)]
    summary = _paired_changes(case, common, settings["thresholds"])
    assert summary["mean_delta_tv"] == pytest.approx(0.03)
    assert summary["mean_delta_entropy"] == pytest.approx((-0.06 - 0.5) / 2)
    assert summary["mean_delta_share_change"] == pytest.approx((0.03, -0.03, 0, 0))
    assert summary["eligible_pairs"] == summary["entropy_pairs"] == 2
    assert summary["joint_pairs"] == summary["tv_pairs"] == 1
    assert summary["joint_events"] == summary["joint_fraction"] == 1


@pytest.fixture
def workspace():
    folder = ROOT / "experiments" / "runs" / f"test-e10-{uuid4().hex}"
    folder.mkdir()
    try:
        yield folder
    finally:
        rmtree(folder)


def test_experiment_entry_point_retains_nulls_all_primary_and_paired_comparisons(settings, workspace):
    for name in (
        "uv.lock", "hypotheses/protocols/E10-v1.0.0.yaml",
        "docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml",
    ):
        copy = workspace / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / name, copy)

    config_path = workspace / "configs/experiments/E10-smoke.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    output = Path("experiments/runs/e10-smoke-test")
    manifest = run_experiment(config_path, output, root=workspace)
    assert manifest["experiment_id"] == "E10"
    assert manifest["seeds"] == [*range(140, 146), *range(240, 248), 340]
    assert manifest["deviations"]
    assert sorted(manifest["outputs"]) == ["results.json", "run.log"]
    result = json.loads((workspace / output / "results.json").read_text(encoding="utf-8"))
    scenarios = result["scenarios"]
    assert set(scenarios) == settings["parameters"]["scenarios"].keys()
    for name, case in scenarios.items():
        primary = case["primary"]
        base, extended = case["models"]["ACCUMULATION"], case["models"]["DISRUPTION"]
        assert len(base["components"]) == len(extended["components"]) == 4
        assert primary["level"] == pytest.approx(1 - 0.05 / 7)
        assert primary["units"] == 8
        assert primary["estimate"] == pytest.approx(fmean(
            before - after for before, after in zip(base["holdout_panel_mse"], extended["holdout_panel_mse"])
        ))
        for model in (base, extended):
            assert model["holdout_panel_mse"] == [
                fmean(scores) for scores in zip(*(component["holdout_panel_mse"] for component in model["components"]))
            ]
        if name in {"common_shock", "source_loss", "N_loss_memory_preserved"}:
            assert extended["holdout_panel_mse"] == base["holdout_panel_mse"]
            assert primary["interval"] == [0, 0]
            assert all(component["dropped_columns"] == [
                "L_increase", "L_decrease", "P_increase", "P_decrease", "I_increase", "I_decrease",
            ] for component in extended["components"])
        early = case["secondary_holdout"]["early_crisis_comparisons"]["common_shock"]
        assert set(early) == {"latent", "raw", "corrected"}
        assert early["latent"]["joint_pairs"] == 8 * 3
        assert case["secondary_holdout"]["compositions"]["latent"]["tv_transitions"] == 8 * 35
        assert case["secondary_holdout"]["compositions"]["latent"]["entropy_windows"] == 8 * 36
    source = scenarios["source_loss"]["secondary_holdout"]["early_crisis_comparisons"]["common_shock"]["latent"]
    assert source["mean_delta_tv"] == source["mean_delta_entropy"] == source["joint_events"] == 0
    assert "link_loss_long_memory" in scenarios["link_loss_constant_N"]["secondary_holdout"]["early_crisis_comparisons"]
    assert "N_loss_memory_preserved" in scenarios["N_loss_memory_lost"]["secondary_holdout"]["early_crisis_comparisons"]
