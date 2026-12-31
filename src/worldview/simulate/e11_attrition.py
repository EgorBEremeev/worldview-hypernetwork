"""E11/B. Раздельное наблюдение носителя, формы, архива и жанра."""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from random import Random
from statistics import fmean

from .common import adjusted_level, bootstrap_indices, effect_status, fold_seeds, mean_effect


_CHANNELS = ("archive", "roster", "second_form", "other_genre")
_STATES = ("alive", "form", "archive_alive", "primary_genre")
_ATTRITION_STATE = {
    "population_only": "alive", "form_loss": "form", "archive_loss": "archive_alive", "genre_shift": "primary_genre",
}
_PROFILES = ("independent", "shared_family")
_CONTRASTS = ("missing_primary", "roster_excess", "form_excess", "other_genre")


@dataclass(frozen=True, slots=True)
class WindowDraws:
    surviving: int
    coverage_masks: tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class History:
    observed_paths: dict[str, tuple[int, ...]]
    latent_state_counts: dict[str, tuple[int, ...]]
    eligible_record_counts: dict[str, tuple[int, ...]]


def _draws(parameters, seed):
    rng = Random(seed)
    size = parameters["initial_agents"]
    surviving = (1 << size) - 1
    hazard = parameters["hazard"]
    archive_p, roster_p, second_p, other_p = (parameters["coverage"][name] for name in _CHANNELS)
    windows = []
    for _ in range(parameters["steps"]):
        archive = roster = second = other = 0
        for index in range(size):
            bit = 1 << index
            if rng.random() < hazard:
                surviving &= ~bit
            if rng.random() < archive_p:
                archive |= bit
            if rng.random() < roster_p:
                roster |= bit
            if rng.random() < second_p:
                second |= bit
            if rng.random() < other_p:
                other |= bit
        windows.append(WindowDraws(surviving, (archive, roster, second, other)))
    return windows


def _project(windows, mechanism, profile, size):
    cohort = (1 << size) - 1
    attrition_state = _ATTRITION_STATE.get(mechanism)
    observed = {name: [] for name in _CHANNELS}
    eligible = {name: [] for name in _CHANNELS}
    state_counts = {name: [] for name in _STATES}
    for window in windows:
        states = {name: window.surviving if name == attrition_state else cohort for name in _STATES}
        for name, mask in states.items():
            state_counts[name].append(mask.bit_count())
        alive, form, archive_alive, primary = states.values()
        living_form = alive & form
        archived_form = living_form & archive_alive
        archive = archived_form & primary
        second = archive if profile == "shared_family" else living_form
        other = archived_form & (cohort ^ primary)
        for channel, available, coverage in zip(
            _CHANNELS, (archive, alive, second, other), window.coverage_masks, strict=True,
        ):
            observed[channel].append(available & coverage)
            eligible[channel].append(available.bit_count())
    return History(
        {name: tuple(path) for name, path in observed.items()},
        {name: tuple(path) for name, path in state_counts.items()},
        {name: tuple(path) for name, path in eligible.items()},
    )


def _calibration_panel(parameters, seed):
    rng = Random(seed)
    probabilities = tuple(parameters["coverage"][name] for name in _CHANNELS)
    opportunities = parameters["steps"] * parameters["initial_agents"]
    counts = [0] * len(_CHANNELS)
    for _ in range(opportunities):
        for index, probability in enumerate(probabilities):
            counts[index] += rng.random() < probability
    return dict(zip(_CHANNELS, counts, strict=True))


def _calibrate(parameters, seeds):
    per_panel = [{"seed": seed, "visible": _calibration_panel(parameters, seed)} for seed in seeds]
    opportunities = len(seeds) * parameters["steps"] * parameters["initial_agents"]
    estimates = {}
    for channel in _CHANNELS:
        count = sum(panel["visible"][channel] for panel in per_panel)
        estimates[channel] = {
            "visible": count, "opportunities": opportunities, "estimated_probability": (count + 0.5) / (opportunities + 1),
        }
    return {"by_channel": estimates, "panels": per_panel}


def _date_bins(steps, width):
    return [(start, min(start + width - 1, steps)) for start in range(1, steps + 1, width)]


def _interval_bounds(bin_counts, bins, late_start, per_window_capacity):
    lower = upper = 0
    for (first, last), count in zip(bins, bin_counts, strict=True):
        if last < late_start:
            continue
        if first >= late_start:
            lower += count
            upper += count
        else:
            early_capacity = (late_start - first) * per_window_capacity
            late_capacity = (last - late_start + 1) * per_window_capacity
            lower += max(0, count - early_capacity)
            upper += min(count, late_capacity)
    return lower, upper


def _calendar(counts, bins, late_start, capacity):
    bin_counts = [sum(counts[first - 1:last]) for first, last in bins]
    lower, upper = _interval_bounds(bin_counts, bins, late_start, capacity)
    actual = sum(counts[late_start - 1:])
    preserves_total = sum(bin_counts) == sum(counts)
    in_bounds = lower <= actual <= upper
    if not (preserves_total and in_bounds):
        raise ValueError("E11 attrition: проверка календарных границ не пройдена")
    return {
        "counts_by_date_bin": bin_counts,
        "binned_total_equals_exact_total": preserves_total,
        "late_lower": lower, "late_upper": upper,
        "actual_late_for_validation": actual, "actual_in_bounds": in_bounds,
    }


def _contrasts(archive, roster, second, other):
    return dict(zip(_CONTRASTS, (1 - archive, roster - archive, second - archive, other), strict=True))


def _estimate(counts, opportunities, calibrated):
    estimates = {channel: counts[channel] / (opportunities * calibrated[channel]) for channel in _CHANNELS}
    return estimates, _contrasts(*(estimates[channel] for channel in _CHANNELS))


def _theory(parameters, mechanism, profile):
    hazard = Fraction(parameters["hazard"])
    steps = parameters["steps"]
    survival = sum((1 - hazard) ** time for time in range(1, steps + 1)) / steps
    mean_available = {
        "stable": (1, 1, 1, 0),
        "population_only": (survival, survival, survival, 0),
        "form_loss": (survival, 1, survival, 0),
        "archive_loss": (survival, 1, survival if profile == "shared_family" else 1, 0),
        "genre_shift": (survival, 1, survival if profile == "shared_family" else 1, 1 - survival),
    }[mechanism]
    return {
        "mean_survival": float(survival),
        "mean_availability_by_channel": dict(zip(_CHANNELS, map(float, mean_available), strict=True)),
        "contrasts": {name: float(value) for name, value in _contrasts(*mean_available).items()},
    }


def _score_panel(seed, history, bins, late_start, size, calibrated):
    observed = {
        channel: [mask.bit_count() for mask in history.observed_paths[channel]]
        for channel in _CHANNELS
    }
    counts = {channel: sum(series) for channel, series in observed.items()}
    opportunities = len(observed["archive"]) * size
    normalized, contrasts = _estimate(counts, opportunities, calibrated)
    return {
        "seed": seed,
        "positive_path_masks_by_channel": history.observed_paths,
        "observed_counts_by_window": observed,
        "observed_totals": counts,
        "latent_state_counts_by_window": history.latent_state_counts,
        "eligible_record_counts_by_window": history.eligible_record_counts,
        "opportunities_per_channel": opportunities,
        "normalized_channel_volumes": normalized,
        "contrasts": contrasts,
        "calendar_by_channel": {
            name: _calendar(series, bins, late_start, size) for name, series in observed.items()
        },
    }


def _expected_positive(mechanism, profile, name):
    return (
        (name == "missing_primary" and mechanism != "stable")
        or (name == "roster_excess" and mechanism in {"form_loss", "archive_loss", "genre_shift"})
        or (name == "form_excess" and mechanism in {"archive_loss", "genre_shift"} and profile == "independent")
        or (name == "other_genre" and mechanism == "genre_shift")
    )


def _primary(panels, mechanism, profile, bootstrap, level, margin):
    output = {}
    for name in _CONTRASTS:
        values = [panel["contrasts"][name] for panel in panels]
        effect = mean_effect(values, bootstrap, level, exact=not any(values))
        status = effect_status(effect["interval"], margin)
        expected = "positive" if _expected_positive(mechanism, profile, name) else "within_margin"
        output[name] = {
            **effect, "level": level, "margin": margin,
            "status": status, "expected_status": expected, "passed": status == expected,
            "holdout_panel_values": values,
        }
    return output


def _calendar_summary(panels):
    output = {}
    for channel in _CHANNELS:
        rows = [panel["calendar_by_channel"][channel] for panel in panels]
        output[channel] = {
            "mean_late_bound_width": fmean(row["late_upper"] - row["late_lower"] for row in rows),
            "actual_late_counts_inside_bounds": sum(row["actual_in_bounds"] for row in rows),
            "binned_totals_matching_exact_totals": sum(row["binned_total_equals_exact_total"] for row in rows),
            "panels": len(rows),
        }
    return output


def _pathwise_invariants(scenarios, seeds):
    def paths(mechanism, profile, index):
        return scenarios[mechanism][profile]["holdout_panels"][index]["positive_path_masks_by_channel"]

    archive_matches = []
    shared_matches = []
    for index, _ in enumerate(seeds):
        reference = paths("population_only", "independent", index)["archive"]
        archive_matches.append(all(
            paths(mechanism, profile, index)["archive"] == reference
            for mechanism in _ATTRITION_STATE for profile in _PROFILES
        ))
        shared_matches.append(paths("form_loss", "shared_family", index) == paths("archive_loss", "shared_family", index))

    def summarize(matches):
        return {
            "panels": len(matches), "matching_panels": sum(matches), "all_identical": all(matches),
            "nonmatching_seeds": [seed for seed, equal in zip(seeds, matches, strict=True) if not equal],
        }

    if not all(archive_matches) or not all(shared_matches):
        raise ValueError("E11 attrition: пути положительных записей должны совпадать")
    return {"archive_four_attrition_mechanisms": summarize(archive_matches),
            "form_loss_archive_loss_shared_all_four_channels": summarize(shared_matches)}


def _validate(config, train_seeds, holdout_seeds):
    parameters, uncertainty = config["parameters"], config["uncertainty"]
    mechanisms = parameters["mechanisms"]
    size, steps, width, late = (parameters[key] for key in ("initial_agents", "steps", "date_bin_width", "late_start"))
    if (
        any(type(value) is not int for value in (size, steps, width, late))
        or size < 1 or steps < 1 or width < 1 or not 1 <= late <= steps
        or len(mechanisms) != 5 or set(mechanisms) != {"stable", *_ATTRITION_STATE}
        or not 0 <= parameters["hazard"] <= 1
        or set(parameters["coverage"]) != set(_CHANNELS)
        or not all(0 < probability <= 1 for probability in parameters["coverage"].values())
    ):
        raise ValueError("E11 attrition: некорректные параметры генератора")
    margin = config["thresholds"]["excess_margin"]
    if (
        not train_seeds or not holdout_seeds or set(train_seeds) & set(holdout_seeds)
        or uncertainty["bootstrap_seed"] in set(train_seeds) | set(holdout_seeds)
        or uncertainty["primary_contrasts"] != 40 or not 0 < uncertainty["familywise_level"] < 1
        or uncertainty["replicates"] < 2 or not isfinite(margin) or margin <= 0
    ):
        raise ValueError("E11 attrition: некорректные параметры удержания или сравнений")


def run(config):
    parameters, uncertainty = config["parameters"], config["uncertainty"]
    train_seeds = list(fold_seeds(config["split"], "train"))
    holdout_seeds = list(fold_seeds(config["split"], "holdout"))
    _validate(config, train_seeds, holdout_seeds)
    calibration = _calibrate(parameters, train_seeds)
    calibrated = {
        channel: summary["estimated_probability"] for channel, summary in calibration["by_channel"].items()
    }
    bootstrap = bootstrap_indices(len(holdout_seeds), uncertainty)
    level = adjusted_level(uncertainty)
    margin = config["thresholds"]["excess_margin"]
    bins = _date_bins(parameters["steps"], parameters["date_bin_width"])
    late_start, size = parameters["late_start"], parameters["initial_agents"]
    draws = [_draws(parameters, seed) for seed in holdout_seeds]

    scenarios = {}
    for mechanism in parameters["mechanisms"]:
        profiles = {}
        for profile in _PROFILES:
            panels = [
                _score_panel(seed, _project(windows, mechanism, profile, size), bins, late_start, size, calibrated)
                for seed, windows in zip(holdout_seeds, draws, strict=True)
            ]
            profiles[profile] = {
                "holdout_panels": panels,
                "theory_at_true_coverage": _theory(parameters, mechanism, profile),
                "calendar_summary": _calendar_summary(panels),
                "primary": _primary(panels, mechanism, profile, bootstrap, level, margin),
            }
        scenarios[mechanism] = profiles

    decisions = [
        item for profiles in scenarios.values() for case in profiles.values() for item in case["primary"].values()
    ]
    return {
        "component": "attrition",
        "train_seeds": train_seeds, "holdout_seeds": holdout_seeds,
        "calendar_bins_inclusive": bins, "late_start_inclusive": late_start,
        "contrast_order": _CONTRASTS,
        "calibration": calibration,
        "scenarios": scenarios,
        "pathwise_invariants": _pathwise_invariants(scenarios, holdout_seeds),
        "primary_comparisons": len(decisions),
        "passed": all(item["passed"] for item in decisions),
    }
