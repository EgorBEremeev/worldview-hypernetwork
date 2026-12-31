from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random

import pytest
import yaml

from worldview.simulate.e11 import run
from worldview.simulate.e11_turnover import (
    Boundary,
    _advance,
    _analytic_bias,
    _estimate,
    _exact_gates,
    _inclusion,
    _observation_draws,
    _potential,
    _realize,
    _schedule,
    _trajectory,
    _truth,
    _visibility,
)


@pytest.fixture
def settings():
    path = Path(__file__).resolve().parents[2] / "configs/experiments/E11-turnover-v0.5.0.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["mode"] = "smoke"
    config["split"] = {"train": {"first_seed": 140, "count": 6}, "holdout": {"first_seed": 240, "count": 8}}
    config["uncertainty"].update(bootstrap_seed=340, replicates=32)
    return config


def test_exact_independent_donors_and_two_cycle_benchmarks():
    results = _exact_gates()
    exact = results["independent_donors"]
    assert exact["probabilities_by_new_W1_count"] == ["1/24", "1/4", "5/12", "1/4", "1/24"]
    assert exact["variance_change_share"] == "5/96"
    assert results["cyclic_alternating"]["variance_change_share"] == "1/12"
    assert results["cyclic_blocked"]["variance_change_share"] == "1/24"
    assert all(case["passed"] and case["mean_change_share"] == "0" for case in results.values())


def test_one_budget_per_slot_covers_both_uses_and_failed_meeting_preserves_w():
    selected = (0, 1)
    proposals = ((0, 1, 1), (1, 2, 1), (0, 2, 1), (0, 3, 1))
    result = _realize(selected, proposals, set(proposals[:-1]), 4, 1)
    assert result.encounters == ((0, 1, 1),)
    assert result.used_time == (1, 1, 0, 0)
    assert result.proposal_count == 3
    assert result.blocked_by_budget == 1
    before = Boundary((0, 1, 2, 3), (0, 1, 0, 1))
    turnover = _advance(before, selected, result.encounters, 1, replace_ids=True)
    relearning = _advance(before, selected, result.encounters, 1, replace_ids=False)
    assert turnover == Boundary((4, 5, 2, 3), (1, 1, 0, 1))
    assert relearning == Boundary((0, 1, 2, 3), (1, 1, 0, 1))
    assert _truth(before, turnover) == ((False, False, True, True), (False, False, False, False))
    assert _truth(before, relearning) == ((True, True, True, True), (True, False, False, False))


def test_matched_proposals_and_w_snapshots_hold_for_local_and_cross_graphs(settings):
    parameters = settings["parameters"]
    graphs = parameters["graph_profiles"]
    edges = _potential(parameters, graphs["mixed"])
    assert len(edges) == 256
    assert len(_potential(parameters, graphs["local"])) == 224
    schedule = list(_schedule(parameters, edges, 475))
    rng = Random(475)
    for selected, proposals in schedule:
        expected = tuple(slot for region in range(4) for slot in rng.sample(range(8 * region, 8 * region + 8), 2))
        ranked = list(edges)
        rng.shuffle(ranked)
        assert selected == expected
        assert proposals == [edge for edge in ranked if edge[0] in expected]
    for name, graph in graphs.items():
        trajectories, steps = _trajectory(parameters, graph, schedule)
        assert any(cost == 2 for step in steps for _, _, cost in step.encounters) == (name == "mixed")
        for a, b in zip(trajectories["turnover"], trajectories["relearning"], strict=True):
            assert a is not b
            assert a.w == b.w
        for step in steps:
            assert max(step.used_time) <= graph["budget"]
            assert len({receiver for receiver, _, _ in step.encounters}) == len(step.encounters)


def test_paired_visibility_draws_are_replayed_in_declared_order(settings):
    parameters = settings["parameters"]
    rng = Random(476 + 10_000_000)
    expected = [
        (tuple((rng.random(), rng.random()) for _ in range(4)),
         tuple((rng.random(), rng.random()) for _ in range(32)))
        for _ in range(16)
    ]
    assert list(_observation_draws(parameters, 476)) == expected
    probabilities = parameters["coverage_profiles"]["low"]["access_probabilities"]
    for mode in ("shared", "independent"):
        first = _visibility(parameters, probabilities, mode, expected[0])
        for index, (left, right) in enumerate(first):
            u, v = expected[0][0][index // 8]
            a, b = expected[0][1][index]
            assert left == (a < probabilities[index % 2][u < 0.5])
            assert right == (b < probabilities[index % 2][(u if mode == "shared" else v) < 0.5])


def test_estimator_and_conditional_bias_match_exact_inclusion_enumeration():
    coverage = ((Fraction(1, 4), Fraction(3, 4)), (Fraction(1, 3), Fraction(2, 3)))
    truth = (Fraction(1, 2), Fraction(1, 2))
    for mode in ("shared", "independent"):
        inclusion = _inclusion(coverage, Fraction(1, 2), mode)
        cases = [(a, b) for a, b in product((0, 1), repeat=2) if mode != "shared" or a == b]
        for method in ("joint", "marginal_product"):
            means = [Fraction(0), Fraction(0)]
            for a, b in cases:
                p_left, p_right = coverage[0][a], coverage[0][b]
                for left_seen, right_seen in product((False, True), repeat=2):
                    probability = (p_left if left_seen else 1 - p_left) * (p_right if right_seen else 1 - p_right)
                    left = ((1, 0) if left_seen else None, (2, 1))
                    right = ((1, 1) if right_seen else None, (3, 1))
                    estimates = _estimate(left, right, inclusion[method])
                    for index, estimate in enumerate(estimates):
                        means[index] += probability * estimate / len(cases)
            predicted = _analytic_bias((True, False), (True, False), inclusion["joint"], inclusion[method])
            assert tuple(float(estimate - true) for estimate, true in zip(means, truth, strict=True)) == pytest.approx(predicted)
            assert all(value == 0 for value in predicted) == (mode == "independent" or method == "joint")
    # Полное совпадение при малом q может дать отрицательную оценку оборота.
    assert _estimate(((1, 0),), ((1, 1),), (0.25, 0.25)) == (-3.0, 4.0)


def test_smoke_dispatch_preserves_64_estimates_and_exact_trajectory_gates(settings):
    result = run(settings, {})
    assert result["component"] == "turnover"
    assert result["primary_comparisons"] == 64
    gates = {key: value for key, value in result["gates"].items() if key != "check_counts"}
    assert gates == {
        "all_trajectory_invariants_passed": True, "graph_panel_histories": 28, "graph_panel_steps": 448,
        "turnover_true_replacement_share": 0.25, "turnover_true_within_id_w_change": 0.0, "relearning_true_replacement_share": 0.0,
    }
    check_counts = result["gates"]["check_counts"]
    assert check_counts["selection_quota_and_uniqueness_by_step"] == 448
    assert check_counts["shared_endpoint_budget_and_accounting_per_slot"] == 448 * 32
    assert check_counts["encounter_in_potential"] == check_counts["selected_receiver_unique_per_step_and_cost_valid"]
    assert len(check_counts) == 7
    for graph in result["scenarios"].values():
        for coverage in graph.values():
            for mode, case in coverage.items():
                assert len(case["holdout_panels"]) == 8
                assert case["truth"]["turnover"] == {"id_turnover": 0.25, "within_id_w_change": 0}
                assert case["truth"]["relearning"]["id_turnover"] == 0
                assert case["truth"]["relearning"]["within_id_w_change"] > 0
                assert case["visibility"]["panels_without_observed_within_id_w_change"]["turnover"] == 8
                assert case["visibility"]["mean_observed_matching_ids_with_w_change"]["relearning"] > 0
                for method, mechanisms in case["estimators"].items():
                    for mechanism, outcomes in mechanisms.items():
                        for outcome, values in outcomes.items():
                            assert values["primary"]["units"] == 8
                            assert values["primary"]["level"] == pytest.approx(1 - 0.05 / 64)
                            assert values["primary"]["estimate"] == pytest.approx(
                                values["raw_bias"]["estimate"] - values["mean_analytic_bias"]
                            )
                            if mode == "independent" or method == "joint":
                                assert values["mean_analytic_bias"] == 0
                            records = [panel["mechanisms"][mechanism]["methods"][method][outcome] for panel in case["holdout_panels"]]
                            assert values["primary"]["estimate"] == pytest.approx(sum(row["centered_bias"] for row in records) / 8)


def test_cli_smoke_loads_frozen_protocol_and_writes_provenance(settings):
    import json
    from shutil import copyfile, rmtree
    from uuid import uuid4

    from worldview.simulate.__main__ import run_experiment

    root = Path(__file__).resolve().parents[2]
    workspace = root / "experiments" / "runs" / f"test-e11-turnover-{uuid4().hex}"
    workspace.mkdir()
    try:
        for name in (
            "uv.lock", "hypotheses/protocols/E11-turnover-v0.5.0.yaml",
            "docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml",
        ):
            target = workspace / name
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(root / name, target)

        config_path = workspace / "configs/experiments/E11-turnover-smoke.yaml"
        config_path.parent.mkdir(parents=True)
        config_path.write_text(yaml.safe_dump(settings), encoding="utf-8")
        output = Path("experiments/runs/e11-turnover-smoke-test")
        manifest = run_experiment(config_path, output, root=workspace)
        assert (manifest["experiment_id"], manifest["protocol_version"]) == ("E11", "0.5.0")
        assert manifest["seeds"] == [*range(140, 146), *range(240, 248), 340]
        assert manifest["deviations"]
        assert sorted(manifest["outputs"]) == ["results.json", "run.log"]
        audit = json.loads((workspace / output / "results.json").read_text(encoding="utf-8"))
        assert audit["primary_comparisons"] == 64
    finally:
        rmtree(workspace)
