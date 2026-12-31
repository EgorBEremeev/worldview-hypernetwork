from fractions import Fraction
from pathlib import Path
from random import Random

import pytest
import yaml

from worldview.simulate.e11_attrition import (
    _CHANNELS,
    _PROFILES,
    _STATES,
    _calibrate,
    _calendar,
    _date_bins,
    _draws,
    _estimate,
    _interval_bounds,
    _project,
    _theory,
)


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def settings():
    path = ROOT / "configs/experiments/E11-attrition-v0.4.0.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["mode"] = "smoke"
    config["split"] = {"train": {"first_seed": 140, "count": 6}, "holdout": {"first_seed": 240, "count": 8}}
    config["uncertainty"].update(bootstrap_seed=340, replicates=32)
    return config


def test_draws_and_projection_match_direct_replay_for_every_agent_and_step(settings):
    parameters = settings["parameters"]
    seed = 375
    rng = Random(seed)
    windows = _draws(parameters, seed)
    projections = {
        (mechanism, profile): _project(windows, mechanism, profile, 32)
        for mechanism in parameters["mechanisms"] for profile in _PROFILES
    }
    attrition_indices = {"population_only": 0, "form_loss": 1, "archive_loss": 2, "genre_shift": 3}
    survival = [True] * 32
    for time in range(16):
        shared_masks = [0] * 4
        expected = {
            case: {"observed": [0] * 4, "eligible": [0] * 4, "latent": [0] * 4}
            for case in projections
        }
        for index in range(32):
            risk = rng.random()
            detection = [rng.random() < parameters["coverage"][channel] for channel in _CHANNELS]
            survival[index] = survival[index] and risk >= parameters["hazard"]
            for channel, visible in enumerate(detection):
                shared_masks[channel] |= int(visible) << index
            for (mechanism, profile), result in expected.items():
                states = [True] * 4
                if mechanism != "stable":
                    states[attrition_indices[mechanism]] = survival[index]
                alive, form, archived, primary = states
                archive = alive and form and archived and primary
                second = alive and form if profile == "independent" else archive
                eligible = [archive, alive, second, alive and form and archived and not primary]
                for channel in range(4):
                    result["latent"][channel] += states[channel]
                    result["eligible"][channel] += eligible[channel]
                    result["observed"][channel] |= int(eligible[channel] and detection[channel]) << index
        assert windows[time].surviving == sum(int(active) << i for i, active in enumerate(survival))
        assert tuple(shared_masks) == windows[time].coverage_masks
        for case, projection in projections.items():
            assert [projection.observed_paths[channel][time] for channel in _CHANNELS] == expected[case]["observed"]
            assert [projection.eligible_record_counts[channel][time] for channel in _CHANNELS] == expected[case]["eligible"]
            assert [projection.latent_state_counts[state][time] for state in _STATES] == expected[case]["latent"]


def test_pathwise_observation_equivalences_do_not_identify_latent_process(settings):
    parameters = settings["parameters"]
    windows = _draws(parameters, 376)
    cases = {
        (mechanism, profile): _project(windows, mechanism, profile, 32)
        for mechanism in parameters["mechanisms"] for profile in _PROFILES
    }
    archive = cases["population_only", "independent"].observed_paths["archive"]
    for mechanism, profile in cases:
        if mechanism != "stable":
            assert cases[mechanism, profile].observed_paths["archive"] == archive
    form = cases["form_loss", "shared_family"]
    archived = cases["archive_loss", "shared_family"]
    assert form.observed_paths == archived.observed_paths
    assert form.latent_state_counts != archived.latent_state_counts
    assert cases["form_loss", "independent"].observed_paths["second_form"] != (
        cases["archive_loss", "independent"].observed_paths["second_form"]
    )


def test_independent_calibration_has_four_new_draws_for_each_opportunity(settings):
    parameters = settings["parameters"]
    seeds = [482, 483]
    result = _calibrate(parameters, seeds)
    totals = dict.fromkeys(_CHANNELS, 0)
    for seed, observed in zip(seeds, result["panels"]):
        rng = Random(seed)
        expected = dict.fromkeys(_CHANNELS, 0)
        for _ in range(512):
            for channel in _CHANNELS:
                expected[channel] += rng.random() < parameters["coverage"][channel]
        assert observed == {"seed": seed, "visible": expected}
        for channel in _CHANNELS:
            totals[channel] += expected[channel]
    assert result["by_channel"] == {
        channel: {"opportunities": 1024, "visible": totals[channel],
                  "estimated_probability": (totals[channel] + 0.5) / 1025}
        for channel in _CHANNELS
    }


def test_full_calendar_bounds_use_only_interval_totals():
    bins = _date_bins(16, 4)
    assert bins == [(1, 4), (5, 8), (9, 12), (13, 16)]
    for count in range(129):
        assert _interval_bounds([0, 0, count, 10], bins, 11, 32) == (10 + max(0, count - 64), 10 + min(count, 64))
    counts = [0] * 8 + [25] * 4 + [10] * 4
    outcome = _calendar(counts, bins, 11, 32)
    assert outcome == {"counts_by_date_bin": [0, 0, 100, 40], "binned_total_equals_exact_total": True,
                       "late_lower": 76, "late_upper": 104, "actual_late_for_validation": 90, "actual_in_bounds": True}
    assert _interval_bounds([2, 4], _date_bins(5, 3), 5, 4) == (0, 4)


def test_theoretical_contrasts_and_estimator_use_only_count_and_calibration(settings):
    parameters = settings["parameters"]
    positive = 1 - sum(Fraction(15, 16) ** age for age in range(1, 17)) / 16
    assert float(positive) == 0.39631949729855576
    positives = {
        "stable": set(), "population_only": {"missing_primary"},
        "form_loss": {"missing_primary", "roster_excess"},
        "archive_loss": {"missing_primary", "roster_excess", "form_excess"},
        "genre_shift": {"missing_primary", "roster_excess", "form_excess", "other_genre"},
    }
    for mechanism, expected in positives.items():
        for profile in _PROFILES:
            theory = _theory(parameters, mechanism, profile)["contrasts"]
            active = expected if profile == "independent" else expected - {"form_excess"}
            assert set(theory) == {"missing_primary", "roster_excess", "form_excess", "other_genre"}
            assert all(value == (float(positive) if contrast in active else 0) for contrast, value in theory.items())

    estimates, contrasts = _estimate(dict(zip(_CHANNELS, (16, 24, 28, 4))), 32, dict.fromkeys(_CHANNELS, 0.5))
    assert tuple(estimates.values()) == (1, 1.5, 1.75, 0.25)
    assert tuple(contrasts.values()) == (0, 0.5, 0.75, 0.25)


@pytest.fixture
def workspace():
    from shutil import rmtree
    from uuid import uuid4

    path = ROOT / "experiments" / "runs" / f"test-e11-attrition-{uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        rmtree(path)


def test_cli_smoke_records_40_panel_comparisons_and_reuses_one_calibration(settings, workspace):
    import json
    from shutil import copyfile
    from statistics import fmean

    from worldview.simulate.__main__ import run_experiment

    for name in (
        "uv.lock", "hypotheses/protocols/E11-attrition-v0.4.0.yaml",
        "docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml",
    ):
        target = workspace / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / name, target)

    config_path = workspace / "configs/experiments/E11-attrition-smoke.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    output = Path("experiments/runs/e11-attrition-smoke-test")
    manifest = run_experiment(config_path, output, root=workspace)
    assert (manifest["experiment_id"], manifest["protocol_version"]) == ("E11", "0.4.0")
    assert manifest["seeds"] == [*range(140, 146), *range(240, 248), 340]
    assert manifest["deviations"]
    assert sorted(manifest["outputs"]) == ["results.json", "run.log"]
    result = json.loads((workspace / output / "results.json").read_text(encoding="utf-8"))
    assert result["component"] == "attrition"
    assert result["calendar_bins_inclusive"] == [[1, 4], [5, 8], [9, 12], [13, 16]]
    assert result["late_start_inclusive"] == 11
    assert result["contrast_order"] == ["missing_primary", "roster_excess", "form_excess", "other_genre"]
    for invariant in result["pathwise_invariants"].values():
        assert invariant == {"panels": 8, "matching_panels": 8, "all_identical": True, "nonmatching_seeds": []}

    calibration = result["calibration"]
    assert [row["seed"] for row in calibration["panels"]] == list(range(140, 146))
    assert all(row["opportunities"] == 6 * 512 for row in calibration["by_channel"].values())
    positive_expectations = 0
    primary_count = 0
    for profiles in result["scenarios"].values():
        for case in profiles.values():
            assert len(case["holdout_panels"]) == 8
            for panel in case["holdout_panels"]:
                assert panel["opportunities_per_channel"] == 512
                for channel in _CHANNELS:
                    observed = panel["observed_counts_by_window"][channel]
                    assert [mask.bit_count() for mask in panel["positive_path_masks_by_channel"][channel]] == observed
                    assert panel["normalized_channel_volumes"][channel] == pytest.approx(
                        sum(observed) / (512 * calibration["by_channel"][channel]["estimated_probability"])
                    )
                    calendar = panel["calendar_by_channel"][channel]
                    assert sum(calendar["counts_by_date_bin"]) == sum(observed)
                    assert calendar["late_lower"] <= sum(observed[10:]) <= calendar["late_upper"]
            for name, primary in case["primary"].items():
                primary_count += 1
                positive_expectations += primary["expected_status"] == "positive"
                assert primary["level"] == pytest.approx(1 - 0.05 / 40)
                assert primary["units"] == 8
                assert primary["holdout_panel_values"] == [panel["contrasts"][name] for panel in case["holdout_panels"]]
                assert primary["estimate"] == pytest.approx(fmean(primary["holdout_panel_values"]))
                assert primary["passed"] == (primary["status"] == primary["expected_status"])
    assert primary_count == result["primary_comparisons"] == 40
    assert positive_expectations == 18
