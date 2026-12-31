"""E10/B. Структурная утрата, изменение W и выборочные свидетельства."""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate, pairwise
from math import fsum, isfinite, log
from random import Random
from statistics import fmean

from .common import adjusted_level, bootstrap_indices, effect_status, fit_ols, fold_seeds, mean_effect


_COMPONENTS = range(4)
_CHANNELS = ("latent", "raw", "corrected")
_STRUCTURAL_INDICES = ("L", "P", "I")
_BASE = ("intercept", "population", "pair", "multi", "stimulus_change")
_EXPANDED = (*_BASE, *(f"{name}_{sign}" for name in _STRUCTURAL_INDICES for sign in ("increase", "decrease")))
_NULL_SCENARIOS = {"common_shock", "source_loss", "N_loss_memory_preserved"}
_SIGNAL_SCENARIOS = {"link_loss_constant_N", "link_loss_long_memory", "N_loss_memory_lost", "institutional_change"}
_WITNESS_SEED_OFFSET = 10_000_000


@dataclass(frozen=True)
class Schedule:
    start: int
    end: int
    amplitude: float
    population: int
    contacts: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Exposure:
    population: float
    pair: float
    multi: int
    stimulus: float
    access: int
    M: float
    L: float
    P: float
    I: float
    latent: tuple[float, ...]


@dataclass(frozen=True)
class Witnesses:
    generated: tuple[int, ...]
    detected: tuple[int, ...]
    component_estimates: tuple[float, ...]


@dataclass(frozen=True)
class Panel:
    schedule: Schedule
    exposures: tuple[Exposure, ...]
    witnesses: tuple[Witnesses, ...]


@dataclass(frozen=True)
class CompositionChange:
    entropy: float | None
    tv: float | None
    share_change: tuple[float, ...] | None


def _schedule(parameters, seed):
    rng = Random(seed)
    start = rng.randint(*parameters["shock_start"])
    duration = rng.randint(*parameters["shock_duration"])
    amplitude = rng.uniform(0.7, 1.0)
    population = rng.randint(90, 150)
    contacts = tuple((rng.randint(10, 20), rng.randint(3, 8)) for _ in range(parameters["windows_per_panel"]))
    return Schedule(start, start + duration, amplitude, population, contacts)


def _exposures(parameters, scenario, schedule):
    size = parameters["windows_per_panel"]
    persistence = parameters["disruption_persistence"]
    structure = scenario["structure"]
    memory = scenario["memory"]
    delta = parameters[f"memory_{memory}"] if memory != "preserved" else None
    j_smooth = n_smooth = 0.0
    M = 1.0
    pair_total = multi_total = 0.0
    for index, (within, multi) in enumerate(schedule.contacts):
        crisis = schedule.start <= index < schedule.end
        amplitude = schedule.amplitude
        stimulus = 0.04 * amplitude if crisis else 0.0
        j = 0.75 * amplitude if crisis and structure == "links" else 0.0
        n = 0.40 * amplitude if crisis and structure == "population" else 0.0
        I = amplitude if index >= schedule.start and structure == "institution" else 0.0
        population = schedule.population * (1 - n)
        pair = within + 4 * (1 - j)
        j_smooth = persistence * j_smooth + (1 - persistence) * j
        n_smooth = persistence * n_smooth + (1 - persistence) * n
        access = int(not crisis or memory == "preserved")
        if delta is not None:
            M = delta * M + (1 - delta) * access
        L = j_smooth * (1 - 0.8 * M)
        P = n_smooth * (1 - M)
        pair_total += pair / 24
        multi_total += multi / 8
        b = 0.035 * pair_total / size + 0.015 * multi_total / size
        ell, d, r = 0.22 * L, 0.22 * P, 0.16 * I
        latent = (0.25 + b + stimulus + ell + d, 0.25 - b - ell / 2 + r,
                  0.25 - stimulus - ell / 2 - d - r / 2, 0.25 - r / 2)
        if not all(0 <= value <= 1 for value in latent):
            raise ValueError("E10: недопустимые латентные вероятности")
        yield Exposure(population, pair, multi, stimulus, access, M, L, P, I, latent)


def _observe(latent, detection, trials, rng):
    cutoffs = tuple(accumulate(latent[:-1]))
    generated, detected = [0] * len(_COMPONENTS), [0] * len(_COMPONENTS)
    for _ in range(trials):
        category_draw, detection_draw = rng.random(), rng.random()
        category = bisect_right(cutoffs, category_draw)
        generated[category] += 1
        detected[category] += detection_draw < detection[category]
    estimates = tuple(detected[k] / (trials * detection[k]) for k in _COMPONENTS)
    return Witnesses(tuple(generated), tuple(detected), estimates)


def _panel(parameters, scenario, seed):
    schedule = _schedule(parameters, seed)
    exposures = tuple(_exposures(parameters, scenario, schedule))
    witness_rng = Random(seed + _WITNESS_SEED_OFFSET)
    trials = parameters["witness_trials"]
    usual = parameters["usual_detection"]
    reduced = parameters["source_loss_detection"]
    full = (usual, usual, usual, usual)
    loss = (usual, usual, reduced, reduced)
    witnesses = tuple(
        _observe(exposure.latent, loss if scenario["source_loss"] and schedule.start <= index < schedule.end else full,
                 trials, witness_rng)
        for index, exposure in enumerate(exposures)
    )
    return Panel(schedule, exposures, witnesses)


def _transitions(panel):
    rows = []
    for previous, current in pairwise(panel.exposures):
        row = {
            "intercept": 1.0,
            "population": current.population / 120,
            "pair": current.pair / 24,
            "multi": current.multi / 8,
            "stimulus_change": current.stimulus - previous.stimulus,
        }
        for name in _STRUCTURAL_INDICES:
            change = getattr(current, name) - getattr(previous, name)
            row[f"{name}_increase"] = max(change, 0.0)
            row[f"{name}_decrease"] = max(-change, 0.0)
        rows.append(row)
    response = [
        tuple(new.component_estimates[k] - old.component_estimates[k] for k in _COMPONENTS)
        for old, new in pairwise(panel.witnesses)
    ]
    return rows, response


def _normalize(values):
    total = sum(values)
    return tuple(value / total for value in values) if total else None


def _change(previous, current):
    if current is None:
        return CompositionChange(None, None, None)
    entropy = -fsum(value * log(value) for value in current if value > 0)
    if previous is None:
        return CompositionChange(entropy, None, None)
    shift = tuple(new - old for old, new in zip(previous, current, strict=True))
    return CompositionChange(entropy, 0.5 * fsum(map(abs, shift)), shift)


def _composition_changes(panel):
    components = {
        "latent": [exposure.latent for exposure in panel.exposures],
        "raw": [_normalize(witnesses.detected) for witnesses in panel.witnesses],
        "corrected": [_normalize(witnesses.component_estimates) for witnesses in panel.witnesses],
    }
    return {
        channel: [_change(previous, current) for previous, current in zip([None, *values[:-1]], values, strict=True)]
        for channel, values in components.items()
    }


def _fit_models(config, train, holdout):
    train_rows = [row for rows, _ in train for row in rows]
    responses = [change for _, changes in train for change in changes]
    tolerance = config["thresholds"]["design_rank_tolerance"]
    models = {}
    for model, columns in (("ACCUMULATION", _BASE), ("DISRUPTION", _EXPANDED)):
        components = []
        for component in _COMPONENTS:
            coefficients, dropped = fit_ols(train_rows, [change[component] for change in responses], columns, tolerance)
            scores = [
                fmean(
                    (fsum(coefficient * row[name] for name, coefficient in coefficients.items()) - change[component]) ** 2
                    for row, change in zip(rows, changes, strict=True)
                )
                for rows, changes in holdout
            ]
            if not all(map(isfinite, scores)):
                raise ValueError("E10: неконечная ошибка на удержании")
            components.append({
                "component": component,
                "coefficients": coefficients,
                "retained_columns": list(coefficients),
                "dropped_columns": dropped,
                "holdout_panel_mse": scores,
                "mean_holdout_mse": fmean(scores),
            })
        macro = [fmean(scores) for scores in zip(*(item["holdout_panel_mse"] for item in components), strict=True)]
        models[model] = {"components": components, "holdout_panel_mse": macro, "mean_holdout_mse": fmean(macro)}
    return models


def _primary(config, scenario, models, bootstrap):
    base = models["ACCUMULATION"]["holdout_panel_mse"]
    disruption = models["DISRUPTION"]["holdout_panel_mse"]
    improvements = [before - after for before, after in zip(base, disruption, strict=True)]
    level = adjusted_level(config["uncertainty"])
    margin = config["thresholds"]["change_mse_margin"]
    estimate = mean_effect(improvements, bootstrap, level, exact=not any(improvements))
    status = effect_status(estimate["interval"], margin)
    expected = "within_margin" if scenario in _NULL_SCENARIOS else "positive"
    return {
        "before": "ACCUMULATION", "after": "DISRUPTION",
        "level": level, "margin": margin, "status": status, "expected_status": expected,
        "passed": status == expected, **estimate,
    }


def _mean(values):
    return fmean(values) if values else None


def _mean_shift(shifts):
    return [fmean(shifts_k) for shifts_k in zip(*shifts, strict=True)] if shifts else [None] * len(_COMPONENTS)


def _describe(changes):
    tv = [item.tv for item in changes if item.tv is not None]
    entropy = [item.entropy for item in changes if item.entropy is not None]
    shares = [item.share_change for item in changes if item.share_change is not None]
    return {
        "mean_tv": _mean(tv), "tv_transitions": len(tv),
        "mean_entropy": _mean(entropy), "entropy_windows": len(entropy),
        "mean_share_change": _mean_shift(shares), "share_change_transitions": len(shares),
    }


def _paired_changes(left, right, thresholds):
    tv, entropy, shares = [], [], []
    joint = available = 0
    for scenario, comparator in zip(left, right, strict=True):
        delta_tv = None
        delta_entropy = None
        if scenario.tv is not None and comparator.tv is not None:
            delta_tv = scenario.tv - comparator.tv
            tv.append(delta_tv)
        if scenario.entropy is not None and comparator.entropy is not None:
            delta_entropy = scenario.entropy - comparator.entropy
            entropy.append(delta_entropy)
        if scenario.share_change is not None and comparator.share_change is not None:
            shares.append(tuple(a - b for a, b in zip(scenario.share_change, comparator.share_change, strict=True)))
        if delta_tv is not None and delta_entropy is not None:
            available += 1
            joint += (
                delta_tv > thresholds["joint_total_variation_margin"]
                and delta_entropy < -thresholds["joint_entropy_margin"]
            )
    return {
        "eligible_pairs": len(left),
        "mean_delta_tv": _mean(tv), "tv_pairs": len(tv),
        "mean_delta_entropy": _mean(entropy), "entropy_pairs": len(entropy),
        "mean_delta_share_change": _mean_shift(shares), "share_change_pairs": len(shares),
        "joint_events": joint, "joint_pairs": available, "joint_fraction": joint / available if available else None,
    }


def _secondary(panels, followup):
    changes = {channel: [] for channel in _CHANNELS}
    early = {channel: [] for channel in _CHANNELS}
    phases = {name: [] for name in ("before", "during", "after")}
    absent = [0] * len(_COMPONENTS)
    positive = [0] * len(_COMPONENTS)
    unidentified = 0
    for panel in panels:
        start, end = panel.schedule.start, panel.schedule.end
        compositions = _composition_changes(panel)
        for channel in _CHANNELS:
            changes[channel].extend(compositions[channel])
            early[channel].extend(compositions[channel][start:start + followup])
        phases["before"].extend(panel.exposures[:start])
        phases["during"].extend(panel.exposures[start:end])
        phases["after"].extend(panel.exposures[end:])
        for exposure, evidence in zip(panel.exposures, panel.witnesses, strict=True):
            unidentified += not any(evidence.detected)
            for k in _COMPONENTS:
                positive[k] += exposure.latent[k] > 0
                absent[k] += exposure.latent[k] > 0 and evidence.detected[k] == 0

    phase_indices = ("population", "pair", "multi", "access", "M", "L", "P", "I")
    return {
        "compositions": {channel: _describe(changes[channel]) for channel in _CHANNELS},
        "phase_indices": {
            name: {"windows": len(exposures), **{
                f"mean_{index}": fmean(getattr(exposure, index) for exposure in exposures)
                for index in phase_indices
            }}
            for name, exposures in phases.items()
        },
        "category_absences_with_positive_latent_probability": absent,
        "windows_with_positive_latent_probability": positive,
        "windows_without_detected_witnesses": unidentified,
    }, early


def _validate(config, train_seeds, holdout_seeds):
    parameters = config["parameters"]
    scenarios = parameters["scenarios"]
    if set(scenarios) != _NULL_SCENARIOS | _SIGNAL_SCENARIOS or any(
        item["structure"] not in {"none", "population", "links", "institution"}
        or item["memory"] not in {"preserved", "fast", "slow"} or type(item["source_loss"]) is not bool
        for item in scenarios.values()
    ):
        raise ValueError("E10: некорректный набор сценариев")

    start, duration = parameters["shock_start"], parameters["shock_duration"]
    size, trials, followup = (
        parameters["windows_per_panel"], parameters["witness_trials"], parameters["followup_windows"],
    )
    if (
        len(start) != 2 or len(duration) != 2
        or any(type(value) is not int for value in (size, trials, followup, *start, *duration))
        or not 1 <= start[0] <= start[1] or not 1 <= followup <= duration[0] <= duration[1]
        or start[1] + duration[1] >= size or trials < 1
        or not 0 < parameters["source_loss_detection"] <= parameters["usual_detection"] <= 1
        or not 0 < parameters["memory_fast"] < parameters["memory_slow"] < 1
        or not 0 < parameters["disruption_persistence"] < 1
    ):
        raise ValueError("E10: некорректные параметры генератора")

    uncertainty = config["uncertainty"]
    thresholds = config["thresholds"]
    margins = ("change_mse_margin", "joint_total_variation_margin", "joint_entropy_margin")
    if (
        uncertainty["primary_contrasts"] != 7 or not 0 < uncertainty["familywise_level"] < 1
        or uncertainty["replicates"] < 2 or not 0 < thresholds["design_rank_tolerance"] < 1
        or not all(isfinite(thresholds[key]) and thresholds[key] > 0 for key in margins)
    ):
        raise ValueError("E10: некорректные параметры регрессии, сравнений или интервалов")
    seeds = set(train_seeds) | set(holdout_seeds)
    witness_seeds = {seed + _WITNESS_SEED_OFFSET for seed in seeds}
    if (
        not train_seeds or not holdout_seeds or set(train_seeds) & set(holdout_seeds)
        or seeds & witness_seeds or uncertainty["bootstrap_seed"] in seeds | witness_seeds
    ):
        raise ValueError("E10: требуются непересекающиеся потоки случайных чисел")


def run(config, _registry):
    parameters = config["parameters"]
    train_seeds = list(fold_seeds(config["split"], "train"))
    holdout_seeds = list(fold_seeds(config["split"], "holdout"))
    _validate(config, train_seeds, holdout_seeds)
    bootstrap = bootstrap_indices(len(holdout_seeds), config["uncertainty"])

    results, early = {}, {}
    for name, scenario in parameters["scenarios"].items():
        train = [_transitions(_panel(parameters, scenario, seed)) for seed in train_seeds]
        holdout = [_panel(parameters, scenario, seed) for seed in holdout_seeds]
        models = _fit_models(config, train, [_transitions(panel) for panel in holdout])
        primary = _primary(config, name, models, bootstrap)
        summary, early[name] = _secondary(holdout, parameters["followup_windows"])
        results[name] = {"models": models, "primary": primary, "secondary_holdout": summary, "passed": primary["passed"]}

    matched_controls = {
        "link_loss_constant_N": "link_loss_long_memory",
        "N_loss_memory_lost": "N_loss_memory_preserved",
    }
    for name, scenario in results.items():
        comparators = ["common_shock"]
        if name in matched_controls:
            comparators.append(matched_controls[name])
        scenario["secondary_holdout"]["early_crisis_comparisons"] = {
            comparator: {
                channel: _paired_changes(early[name][channel], early[comparator][channel], config["thresholds"])
                for channel in _CHANNELS
            }
            for comparator in comparators
        }

    return {
        "scenarios": results,
        "train_seeds": train_seeds,
        "holdout_seeds": holdout_seeds,
        "passed": all(result["passed"] for result in results.values()),
    }
