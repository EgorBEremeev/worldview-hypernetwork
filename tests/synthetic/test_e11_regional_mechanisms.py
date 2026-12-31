from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path
from random import Random

import pytest
import yaml

from worldview.simulate.e11_regional_mechanisms import _blocks, _cochange, _history, _panel, _reported_traces


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def settings():
    path = ROOT / "configs/experiments/E11-regional-mechanisms-v0.3.0.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["mode"] = "smoke"
    config["split"] = {"train": {"first_seed": 140, "count": 6}, "holdout": {"first_seed": 240, "count": 8}}
    config["uncertainty"].update(bootstrap_seed=340, replicates=32)
    return config


def test_warmup_and_all_draws_are_replayed_before_state_update(settings):
    parameters = settings["parameters"]
    seed = 375
    rng = Random(seed)
    histories = {name: list(_history(parameters, name, seed)) for name in parameters["mechanisms"]}
    prior = {name: [index % 2 for index in range(32)] for name in histories}
    roles = [index % 2 for index in range(32)]
    for time in range(33):
        stimuli = [(rng.randrange(2), rng.randrange(2)) for _ in range(4)]
        next_states = {name: [] for name in histories}
        next_roles = []
        for index in range(32):
            mentor, role_change = rng.randrange(2), rng.randrange(2)
            change, witness = rng.random(), rng.random()
            errors = tuple(rng.random() for _ in range(3))
            joint = rng.random()
            stimulus, independent = stimuli[index // 8]
            next_role = roles[index] ^ role_change
            next_roles.append(next_role)
            for name, history in histories.items():
                event = history[time][index]
                w = prior[name][index]
                c = mentor ^ w
                drivers = {"role_reinterpretation": role_change, "diffusion_only": c, "common_shock": stimulus,
                           "hidden_region_process": stimulus}
                flipped = change < 0.125 if name == "independent_innovation" else drivers[name] and change < 0.25
                assert (event.mentor, event.prior_w, event.after_w, event.after_role) == (mentor, w, w ^ flipped, next_role)
                assert event.changed == flipped
                assert event.raw_traces == (c, role_change, independent if name == "hidden_region_process" else stimulus)
                assert (event.witness_draw, event.error_draws, event.join_draw) == (witness, errors, joint)
                next_states[name].append(w ^ flipped)
        assert next_states["common_shock"] == next_states["hidden_region_process"]
        prior, roles = next_states, next_roles


def test_previous_interval_replays_raw_trace_then_uses_current_error_draws(settings):
    parameters = settings["parameters"]
    start, first, *_ = _history(parameters, "diffusion_only", 376)
    misdated = parameters["trace_profiles"]["misdated"]
    assert any(a.raw_traces != b.raw_traces and b.join_draw < 0.5 for a, b in zip(start, first))
    assert any(a.raw_traces != b.raw_traces and b.join_draw >= 0.5 for a, b in zip(start, first))
    for old, event in zip(start, first):
        recorded = _reported_traces(event, old, misdated)
        source = old.raw_traces if event.join_draw < 0.5 else event.raw_traces
        assert recorded == source
        mixed = _reported_traces(event, old, {"previous_join": 0.5, "flip": 0.25})
        assert mixed == tuple(value ^ (draw < 0.25) for value, draw in zip(source, event.error_draws))


def test_profiles_preserve_observation_mask_and_warmup_is_not_scored(settings):
    parameters = settings["parameters"]
    cases = {name: _panel(parameters, name, 377) for name in parameters["mechanisms"]}
    common = cases["common_shock"]["summary"]
    hidden = cases["hidden_region_process"]["summary"]
    assert common == hidden
    assert len(common["true_W_state_masks_after_each_window_including_warmup"]) == 33
    assert common["possible_transitions"] == 32 * 32
    for case in cases.values():
        summary = case["summary"]
        assert summary["observed_transitions"] == common["observed_transitions"]
        assert summary["complete_blocks"] == common["complete_blocks"]
        for per_trace in case["trace_counts"].values():
            assert all(sum(sum(outcomes) for outcomes in groups) == summary["observed_transitions"] for groups in per_trace)
            assert all(sum(outcomes[1] for outcomes in groups) == summary["observed_changes"] for groups in per_trace)
    assert cases["common_shock"]["trace_counts"]["aligned"][2] != cases["hidden_region_process"]["trace_counts"]["aligned"][2]


def test_exact_marginal_transition_laws_and_regional_covariance():
    # Для каждого вектора W считаем условную вероятность, перебирая активаторы по участникам.
    states = list(product((0, 1), repeat=4))
    prior = (0, 1, 0, 1)
    for after in states:
        changed = tuple(previous ^ current for previous, current in zip(prior, after, strict=True))
        innovation = prod(Fraction(1 if flip else 7, 8) for flip in changed)
        for flip_by_contact in (False, True):
            marginal = Fraction(0)
            for drivers in states:
                rates = [
                    Fraction(((driver ^ previous) if flip_by_contact else driver), 4)
                    for driver, previous in zip(drivers, prior, strict=True)
                ]
                marginal += Fraction(1, 16) * prod(p if flip else 1 - p for p, flip in zip(rates, changed))
            assert marginal == innovation

    # Здесь U — равномерная дискретная копия независимого шума, достаточная для порога 1/4.
    trials = list(product(range(2), range(2), range(4), range(4)))
    within = sum(s and u == 0 and v == 0 for s, _, u, v in trials)
    between = sum(s and t and u == 0 and v == 0 for s, t, u, v in trials)
    assert Fraction(within, len(trials)) - Fraction(1, 8) ** 2 == Fraction(1, 64)
    assert Fraction(between, len(trials)) - Fraction(1, 8) ** 2 == 0


def test_block_order_and_complete_case_contract(settings):
    from dataclasses import replace

    blocks = _blocks(4, 8)
    assert blocks == [(0, 1, 8, 9), (2, 3, 10, 11), (4, 5, 12, 13), (6, 7, 14, 15),
                      (16, 17, 24, 25), (18, 19, 26, 27), (20, 21, 28, 29), (22, 23, 30, 31)]
    frame = next(_history(settings["parameters"], "independent_innovation", 378))
    frame = [replace(event, changed=index in {0, 1, 2, 10}) for index, event in enumerate(frame)]
    complete = [True] * 32
    assert _cochange(frame, complete, blocks) == (0, 8)
    complete[3] = False
    assert _cochange(frame, complete, blocks) == (1, 7)
    assert _cochange(frame, [False] * 32, blocks) == (0, 0)


def test_exact_profile_and_selective_archive_benchmarks(settings):
    from worldview.simulate.e11_regional_mechanisms import _selection_theory, _trace_theory

    parameters = settings["parameters"]
    gains = {"aligned": Fraction(1, 64), "noisy": Fraction(1, 256), "misdated": Fraction(1, 256), "blind": Fraction(0)}
    for profile, spec in parameters["trace_profiles"].items():
        flip, join = Fraction(spec["flip"]), Fraction(spec["previous_join"])
        exact_difference = (1 - join) * (1 - 2 * flip) / 4
        theory = _trace_theory(parameters, "diffusion_only", "C", spec)
        assert theory["conditional_change_probability_difference"] == exact_difference
        assert theory["ideal_brier_gain"] == gains[profile]
        assert _trace_theory(parameters, "hidden_region_process", "S", spec)["ideal_brier_gain"] == 0

    archive = [
        [Fraction(1, 2) * Fraction(1 if y else 7, 8) * (Fraction(9, 10) if c == y else Fraction(1, 2))
         for y in (0, 1)]
        for c in (0, 1)
    ]
    assert archive[1][1] / sum(archive[1]) == Fraction(9, 44)
    assert archive[0][1] / sum(archive[0]) == Fraction(5, 68)
    assert sum(archive[1]) / sum(map(sum, archive)) == Fraction(11, 28)
    reweighted = [
        [mass / (Fraction(9, 10) if c == y else Fraction(1, 2)) for y, mass in enumerate(row)]
        for c, row in enumerate(archive)
    ]
    assert sum(map(sum, reweighted)) == 1
    assert [row[1] / sum(row) for row in reweighted] == [Fraction(1, 8)] * 2
    theory = _selection_theory(parameters)
    assert theory["archived_probability_trace_1"] == pytest.approx(Fraction(11, 28))
    assert theory["archived_change_probabilities"] == pytest.approx((Fraction(5, 68), Fraction(9, 44)))
    assert theory["weighted_ideal_brier_gain"] == 0


def test_weighted_fit_keeps_smoothing_and_panel_risk_divides_by_total_weight():
    from worldview.simulate.e11_regional_mechanisms import _frequencies, _panel_brier

    train = [[[2, 0], [1, 2]], [[3, 1], [1, 2]]]
    weights = ((2, 1), (1, 3))
    fit = _frequencies(train, weights)
    assert fit["TRACE"] == pytest.approx((1.5 / 12, 12.5 / 15))
    assert fit["MARGINAL"] == pytest.approx(13.5 / 26)

    holdout = [[2, 3], [4, 1]]
    score = _panel_brier(holdout, weights, fit)
    assert score["brier_weight_sum"] == 14
    p0, p1 = fit["TRACE"]
    assert score["TRACE_brier"] == pytest.approx(
        (4 * p0 ** 2 + 3 * (1 - p0) ** 2 + 4 * p1 ** 2 + 3 * (1 - p1) ** 2) / 14
    )
    assert _panel_brier([[0, 0], [0, 0]], weights, fit)["brier_gain"] is None


def test_no_observed_transition_or_complete_block_is_non_identifiable(settings):
    from worldview.simulate.e11 import run

    settings["parameters"]["witness_probability"] = 0
    data = run(settings, {})
    for scenario in data["scenarios"].values():
        comparisons = [row for profile in scenario["profiles"].values() for row in profile.values()]
        comparisons.append(scenario["aligned_regional_cochange"])
        for comparison in comparisons:
            primary = comparison["primary"]
            assert primary["estimate"] is primary["interval"] is None
            assert primary["status"] == "non_identifiable"
            assert primary["holdout_panel_values"] == [None] * 8
            assert primary["undefined_seeds"] == list(range(240, 248))
    # Селективный контроль задаёт собственные вероятности наблюдения.
    assert data["selective_witness"]["weighted"]["primary"]["estimate"] is not None


@pytest.fixture
def workspace():
    from shutil import rmtree
    from uuid import uuid4

    path = ROOT / "experiments" / "runs" / f"test-e11-regional-{uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        rmtree(path)


def test_cli_smoke_has_67_comparisons_and_panel_level_inputs(settings, workspace):
    import json
    from shutil import copyfile
    from statistics import fmean

    from worldview.simulate.__main__ import run_experiment

    for name in (
        "uv.lock", "hypotheses/protocols/E11-regional-mechanisms-v0.3.0.yaml",
        "docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml",
    ):
        target = workspace / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / name, target)

    config_path = workspace / "configs/experiments/E11-regional-mechanisms-smoke.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    output = Path("experiments/runs/e11-regional-smoke-test")
    manifest = run_experiment(config_path, output, root=workspace)
    assert (manifest["experiment_id"], manifest["protocol_version"]) == ("E11", "0.3.0")
    assert manifest["seeds"] == [*range(140, 146), *range(240, 248), 340]
    assert manifest["deviations"]
    assert sorted(manifest["outputs"]) == ["results.json", "run.log"]
    result = json.loads((workspace / output / "results.json").read_text(encoding="utf-8"))
    assert result["component"] == "regional_mechanisms"
    assert result["shared_stress_invariant"] == {"panel_count": 14, "identical_W_paths": 14, "all_identical": True}

    all_primary = []
    for name, scenario in result["scenarios"].items():
        for profile in scenario["profiles"].values():
            assert set(profile) == {"TRACE_C", "TRACE_R", "TRACE_S"}
            for model in profile.values():
                primary = model["primary"]
                assert primary["holdout_panel_values"] == [
                    panel["MARGINAL_brier"] - panel["TRACE_brier"] for panel in model["holdout_panels"]
                ]
                all_primary.append(primary)
        regional = scenario["aligned_regional_cochange"]
        assert regional["theoretical"] == (1 / 64 if name in {"common_shock", "hidden_region_process"} else 0)
        assert regional["primary"]["holdout_panel_values"] == [
            panel["cochange_numerator_before_division_by_two"] / (2 * panel["complete_blocks"])
            for panel in scenario["holdout_panels"]
        ]
        all_primary.append(regional["primary"])
    selection = result["selective_witness"]
    for a, b in zip(selection["unweighted"]["holdout_panels"], selection["weighted"]["holdout_panels"]):
        assert a["observed_counts_by_trace_and_change"] == b["observed_counts_by_trace_and_change"]
        assert a["brier_weight_sum"] < b["brier_weight_sum"]
    all_primary.extend(selection[mode]["primary"] for mode in ("weighted", "unweighted"))
    assert len(all_primary) == result["primary_comparisons"] == 67
    for primary in all_primary:
        assert primary["units"] == 8
        assert primary["level"] == pytest.approx(1 - 0.05 / 67)
        assert primary["estimate"] == pytest.approx(fmean(primary["holdout_panel_values"]))
        assert primary["passed"] == (primary["status"] == primary["expected_status"])
