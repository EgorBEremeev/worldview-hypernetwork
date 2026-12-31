from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from random import Random

import pytest
import yaml

from worldview.simulate.e11 import run
from worldview.simulate.e11_linkage import (
    ObservedSlot,
    _accumulate_observations,
    _analytical_bias,
    _degenerate_gate,
    _empty_counts,
    _estimate,
    _exact_gates,
    _linkage_draws,
    _observe,
)
from worldview.simulate.e11_turnover import Boundary


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def settings():
    path = ROOT / "configs/experiments/E11-turnover-v0.5.0.yaml"
    source = yaml.safe_load(path.read_text(encoding="utf-8"))
    parameters = deepcopy(source["parameters"])
    parameters.update(
        design="linkage",
        linkage_profiles={
            "clear": {"t": [0.95, 0.95], "f": [0.02, 0.02]},
            "weak": {"t": [0.65, 0.65], "f": [0.45, 0.45]},
            "differential": {"t": [0.95, 0.75], "f": [0.02, 0.25]},
            "degenerate": {"t": [0.5, 0.5], "f": [0.5, 0.5]},
        },
    )
    del parameters["graph_profiles"]["local"]
    return {
        "mode": "smoke", "parameters": parameters,
        "split": {"train": {"first_seed": 140, "count": 6}, "holdout": {"first_seed": 240, "count": 8}},
        "uncertainty": {"bootstrap_seed": 340, "replicates": 32, "familywise_level": 0.95, "primary_contrasts": 24},
        "thresholds": {"equivalence_margin": 0.12},
    }


def test_exact_conditional_expectations_for_four_states(settings):
    control = _exact_gates(settings["parameters"])
    for rows in control.values():
        assert [(row["S"], row["G"]) for row in rows] == [(0, 0), (0, 1), (1, 0), (1, 1)]
        for row in rows:
            assert Fraction(row["expected_corrected_retained_contribution"]) == row["S"]
            assert Fraction(row["expected_corrected_changed_contribution"]) == row["G"] * row["S"]
    differential = control["differential"]
    assert Fraction(differential[1]["expected_wrong_g0_retained_contribution"]) == Fraction(23, 93)
    assert Fraction(differential[3]["expected_wrong_g0_retained_contribution"]) == Fraction(73, 93)
    for position in (0, 2):
        row = differential[position]
        assert Fraction(row["expected_wrong_g0_retained_contribution"]) == row["S"]


def test_observation_exposes_index_and_w_without_true_ids():
    prior = Boundary((91, 92, 93, 94), (0, 1, 0, 1))
    after = Boundary((91, 222, 93, 333), (1, 0, 1, 1))
    visible = ((True, True), (True, True), (True, False), (False, True))
    uniforms = (0.8, 0.2, 0.1, 0.1)
    rates = {"t": [0.95, 0.75], "f": [0.02, 0.25]}
    observed = _observe(prior, after, visible, uniforms, rates)
    assert observed == (
        ObservedSlot(0, 0, 1, False), ObservedSlot(1, 1, 0, True),
        ObservedSlot(2, 0, None, None), ObservedSlot(3, None, 1, None),
    )
    counts = _empty_counts()
    _accumulate_observations(counts, observed)
    assert counts == [[[0, 0], [1, 0]], [[0, 0], [0, 1]]]


def test_estimator_uses_G_for_negative_L_no_clipping_and_known_joint():
    rates = {"t": [0.95, 0.75], "f": [0.02, 0.25]}
    counts = [[[0, 0], [1, 0]], [[0, 0], [0, 0]]]
    assert _estimate(counts, 4, (0.5, 0.3), "corrected", rates) == (1.25, -0.25)
    assert _estimate(counts, 4, (0.5, 0.3), "naive", rates) == (1, 0)
    assert _estimate(counts, 4, (0.5, 0.3), "wrong_g0", rates) == pytest.approx((1 + 1 / 93, -1 / 93))
    assert _analytical_bias([[0, 1], [1, 0]], 2, "wrong_g0", rates) == pytest.approx((-23 / 186, 23 / 186))
    assert _analytical_bias([[0, 0], [0, 2]], 2, "wrong_g0", rates) == pytest.approx((20 / 93, -20 / 93))


def test_linkage_draws_replay_full_tape_and_degeneration_is_pathwise(settings):
    parameters = settings["parameters"]
    rng = Random(555 + 20_000_000)
    assert _linkage_draws(parameters, 555) == tuple(tuple(rng.random() for _ in range(32)) for _ in range(16))
    first = Boundary((0, 1), (0, 1))
    retain = Boundary((0, 1), (1, 0))
    replace = Boundary((2, 1), (1, 0))
    specification = parameters["linkage_profiles"]["degenerate"]
    trajectory = {"turnover": [first, replace], "relearning": [first, retain]}
    result = _degenerate_gate(trajectory, [((True, True), (False, True))], [(0.2, 0.8)], specification)
    assert result == {"slot_pairs": 2, "observed_boundary_records": 3, "observed_link_labels": 1}

    wrong_w = {**trajectory, "relearning": [first, Boundary(retain.ids, (1, 1))]}
    with pytest.raises(ValueError, match="весь видимый поток"):
        _degenerate_gate(wrong_w, [((True, True), (False, True))], [(0.2, 0.8)], specification)


def test_smoke_dispatch_contains_24_primary_contrasts(settings):
    result = run(settings, {})
    assert result["component"] == "linkage"
    assert result["primary_comparisons"] == 24
    assert result["diagnostic_seeds"] == list(range(140, 146))
    assert result["holdout_seeds"] == list(range(240, 248))
    for gate in result["degenerate_observed_stream_invariant"].values():
        assert gate["panels"] == 14
        assert gate["slot_pairs"] == 14 * 32 * 16
        assert gate["all_observed_streams_equal"]
        assert not gate["identifiable"]
    for coverage in result["scenarios"].values():
        for name, case in coverage.items():
            assert len(case["holdout_panels"]) == 8
            assert set(case["estimators"]) == ({"corrected", "naive", "wrong_g0"} if name == "differential" else {"corrected", "naive"})
            assert case["truth"]["turnover"] == {"id_turnover": 0.25, "within_id_w_change": 0.0}
            assert case["truth"]["relearning"]["id_turnover"] == 0
            false_positives = case["false_positive_observed_W_changes"]
            counts = [panel["mechanisms"]["turnover"]["observed_false_positive_w_changes"] for panel in case["holdout_panels"]]
            assert false_positives["count"] == sum(counts)
            assert false_positives["panel_share"] == sum(count > 0 for count in counts) / 8
            for method, mechanisms in case["estimators"].items():
                for mechanism, outcomes in mechanisms.items():
                    for outcome, values in outcomes.items():
                        scores = [p["mechanisms"][mechanism]["methods"][method][outcome] for p in case["holdout_panels"]]
                        assert values["mean_analytic_bias"] == pytest.approx(sum(row["analytic_bias"] for row in scores) / 8)
                        if method == "corrected":
                            primary = values["primary"]
                            assert primary["level"] == pytest.approx(1 - 0.05 / 24)
                            assert primary["units"] == 8
                            assert primary["holdout_panel_values"] == [row["raw_bias"] for row in scores]
                            assert values["mean_analytic_bias"] == 0
                        else:
                            assert "primary" not in values
    assert result["scenarios"]["high"]["weak"]["false_positive_observed_W_changes"]["count"] > 0
