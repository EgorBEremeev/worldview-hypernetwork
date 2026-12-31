import json
from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path
from random import Random
from shutil import copyfile, rmtree
from statistics import fmean
from uuid import uuid4

import pytest
import yaml

from worldview.simulate.__main__ import run_experiment
from worldview.simulate.e11 import run
from worldview.simulate.e11_mechanism_trace import _brier, _fit, _history, _theory


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def settings():
    path = ROOT / "configs/experiments/E11-mechanism-trace-v0.2.0.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["mode"] = "smoke"
    config["split"] = {"train": {"first_seed": 140, "count": 6}, "holdout": {"first_seed": 240, "count": 8}}
    config["uncertainty"].update(bootstrap_seed=340, replicates=32)
    return config


def test_exact_equal_marginal_transition_laws():
    vectors = list(product((0, 1), repeat=4))
    before = (0, 1, 0, 1)
    for after in vectors:
        changes = [a != b for a, b in zip(before, after)]
        innovation = prod(Fraction(1 if changed else 7, 8) for changed in changes)
        diffusion = Fraction(0)
        for mentors in vectors:
            probabilities = [Fraction(mentor != orientation, 4) for mentor, orientation in zip(mentors, before)]
            diffusion += Fraction(1, 16) * prod(p if changed else 1 - p for p, changed in zip(probabilities, changes))
        assert innovation == diffusion


def test_three_error_levels_match_exact_conditional_probabilities_and_brier(settings):
    parameters = settings["parameters"]
    for mechanism in ("innovation", "diffusion"):
        for error, expected_diff, expected_gain in (
            (Fraction(0), Fraction(1, 4), Fraction(1, 64)),
            (Fraction(1, 4), Fraction(1, 8), Fraction(1, 256)),
            (Fraction(1, 2), Fraction(0), Fraction(0)),
        ):
            empirical_theory = _theory(parameters, mechanism, error)
            probabilities = []
            for trace in (0, 1):
                joint_change = Fraction(0)
                for opposite in (0, 1):
                    trace_probability = 1 - error if trace == opposite else error
                    p_change = Fraction(1, 8) if mechanism == "innovation" else Fraction(opposite, 4)
                    joint_change += Fraction(1, 2) * trace_probability * p_change
                probabilities.append(joint_change / Fraction(1, 2))
            p0, p1 = probabilities
            assert empirical_theory["change_probability_trace_0"] == p0
            assert empirical_theory["change_probability_trace_1"] == p1
            assert empirical_theory["marginal_change_probability"] == Fraction(1, 8)
            assert empirical_theory["conditional_probability_difference"] == (expected_diff if mechanism == "diffusion" else 0)
            assert empirical_theory["ideal_brier_gain"] == (expected_gain if mechanism == "diffusion" else 0)


def test_same_contacts_and_masks_with_correct_draw_order_and_past_state(settings):
    parameters = settings["parameters"]
    seed = 375
    rng = Random(seed)
    reference = {
        (mechanism, error): list(_history(parameters, mechanism, error, seed))
        for mechanism in parameters["mechanisms"] for error in parameters["trace_errors"]
    }
    orientations = {mechanism: [i % 2 for i in range(12)] for mechanism in parameters["mechanisms"]}
    for step in range(24):
        next_orientations = {mechanism: [] for mechanism in parameters["mechanisms"]}
        for learner in range(12):
            mentor, change, trace, witness = rng.randrange(2), rng.random(), rng.random(), rng.random()
            for mechanism, error in reference:
                event = reference[mechanism, error][step][learner]
                before = orientations[mechanism][learner]
                opposite = mentor != before
                changed = change < 0.125 if mechanism == "innovation" else opposite and change < 0.25
                assert (event.mentor, event.before, event.after) == (mentor, before, before ^ changed)
                assert event.witnessed == (witness < 0.7)
                assert event.trace == (opposite ^ (trace < error))
                if error == 0:
                    next_orientations[mechanism].append(event.after)
        orientations = next_orientations


def test_fit_pseudocount_and_panel_brier_uses_witnessed_transitions():
    trained = _fit([((7, 2), (1, 1)), ((0, 4), (0, 2))])
    assert trained["transitions_by_trace"] == [7, 6]
    assert trained["changes_by_trace"] == [1, 3]
    assert trained["TRACE"] == [1.5 / 8, 3.5 / 7]
    assert trained["MARGINAL"] == 4.5 / 14
    assert _fit([((0, 0), (0, 0))])["TRACE"] == [0.5, 0.5]
    assert _brier((0.2, 0.5), (2, 2), (1, 1)) == pytest.approx((0.8 ** 2 + 0.2 ** 2 + 2 * 0.5 ** 2) / 4)
    assert _brier((0.2, 0.5), (0, 0), (0, 0)) is None


def test_missing_panels_are_not_replaced_by_zero_in_primary(settings):
    settings["parameters"]["witness_probability"] = 0
    result = run(settings, {})
    for scenario in result["scenarios"].values():
        primary = scenario["primary"]
        assert primary["estimate"] is primary["interval"] is None
        assert primary["units"] == 8
        assert primary["undefined_seeds"] == list(range(240, 248))
        assert primary["status"] == "non_identifiable"
        assert not primary["passed"]
        assert scenario["holdout_summary"]["observed_change_rate"] is None
        assert scenario["holdout_summary"]["true_change_rate"] is not None
        assert all(panel["brier_gain"] is None for panel in scenario["holdout_panels"])


@pytest.fixture
def workspace():
    folder = ROOT / "experiments" / "runs" / f"test-e11-trace-{uuid4().hex}"
    folder.mkdir()
    try:
        yield folder
    finally:
        rmtree(folder)


def test_experiment_entry_point_records_six_primary_outcomes(settings, workspace):
    for name in (
        "uv.lock", "hypotheses/protocols/E11-mechanism-trace-v0.2.0.yaml",
        "docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml",
    ):
        copy = workspace / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / name, copy)

    config_path = workspace / "configs/experiments/E11-mechanism-trace-smoke.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    output = Path("experiments/runs/e11-trace-smoke-test")
    manifest = run_experiment(config_path, output, root=workspace)
    assert manifest["experiment_id"] == "E11"
    assert manifest["protocol_version"] == "0.2.0"
    assert manifest["seeds"] == [*range(140, 146), *range(240, 248), 340]
    assert manifest["deviations"]
    result = json.loads((workspace / output / "results.json").read_text(encoding="utf-8"))
    assert result["component"] == "mechanism_trace"
    assert len(result["scenarios"]) == 6
    reference = result["scenarios"]["innovation_e0"]["holdout_panels"]
    for case in result["scenarios"].values():
        primary = case["primary"]
        panels = case["holdout_panels"]
        assert primary["level"] == pytest.approx(1 - 0.05 / 6)
        assert primary["units"] == len(panels) == 8
        assert primary["estimate"] == pytest.approx(fmean(panel["brier_gain"] for panel in panels))
        assert primary["passed"] == (primary["status"] == primary["expected_status"])
        for panel, paired in zip(panels, reference):
            assert panel["seed"] == paired["seed"]
            assert sum(panel["contacts_by_reported_trace"]) == 12 * 24
            assert sum(panel["observed_transitions_by_trace"]) == sum(paired["observed_transitions_by_trace"])
            assert panel["unobserved_transitions"] == paired["unobserved_transitions"]
            assert panel["brier_gain"] == panel["MARGINAL_brier"] - panel["TRACE_brier"]
