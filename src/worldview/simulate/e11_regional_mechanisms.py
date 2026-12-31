"""E11/B. Роль, контакт, региональный драйвер и отбор свидетельств."""

from dataclasses import dataclass
from math import isfinite
from random import Random
from statistics import fmean

from .common import adjusted_level, bootstrap_indices, effect_status, fold_seeds, mean_effect


_TRACES = ("C", "R", "S")
_MECHANISMS = ("independent_innovation", "role_reinterpretation", "diffusion_only", "common_shock", "hidden_region_process")
_PROFILES = ("aligned", "noisy", "misdated", "blind")
_TRUE_TRACE = {"role_reinterpretation": "R", "diffusion_only": "C", "common_shock": "S"}
_REGIONAL = {"common_shock", "hidden_region_process"}


@dataclass(frozen=True, slots=True)
class Event:
    mentor: int
    prior_w: int
    after_w: int
    after_role: int
    true_stimulus: int
    independent_stimulus: int
    raw_traces: tuple[int, int, int]
    changed: bool
    witness_draw: float
    error_draws: tuple[float, float, float]
    join_draw: float


def _history(parameters, mechanism, seed):
    rng = Random(seed)
    regions = parameters["regions"]
    per_region = parameters["agents_per_region"]
    states = roles = tuple(index % 2 for index in range(regions * per_region))
    for _ in range(parameters["steps"] + 1):
        stimuli = [(rng.randrange(2), rng.randrange(2)) for _ in range(regions)]
        frame = []
        for region, (stimulus, independent_stimulus) in enumerate(stimuli):
            reported_stimulus = independent_stimulus if mechanism == "hidden_region_process" else stimulus
            for index in range(region * per_region, (region + 1) * per_region):
                mentor, role_change = rng.randrange(2), rng.randrange(2)
                change_draw, witness_draw = rng.random(), rng.random()
                errors = (rng.random(), rng.random(), rng.random())
                join_draw = rng.random()
                prior_w = states[index]
                contact = mentor ^ prior_w
                if mechanism == "independent_innovation":
                    changed = change_draw < parameters["change_innovation"]
                else:
                    driver = role_change if mechanism == "role_reinterpretation" else contact if mechanism == "diffusion_only" else stimulus
                    changed = bool(driver and change_draw < parameters["change_with_driver"])
                frame.append(Event(
                    mentor, prior_w, prior_w ^ changed, roles[index] ^ role_change, stimulus, independent_stimulus,
                    (contact, role_change, reported_stimulus), changed, witness_draw, errors, join_draw,
                ))
        yield frame
        states = tuple(event.after_w for event in frame)
        roles = tuple(event.after_role for event in frame)


def _reported_traces(event, previous, profile):
    raw = previous.raw_traces if event.join_draw < profile["previous_join"] else event.raw_traces
    flip = profile["flip"]
    return tuple(value ^ (draw < flip) for value, draw in zip(raw, event.error_draws, strict=True))


def _blocks(regions, per_region):
    return [
        (r * per_region + i, r * per_region + i + 1, (r + 1) * per_region + i, (r + 1) * per_region + i + 1)
        for r in range(0, regions, 2) for i in range(0, per_region, 2)
    ]


def _cochange(frame, observed, blocks):
    numerator = complete = 0
    for indices in blocks:
        if all(observed[index] for index in indices):
            a, b, c, d = (frame[index].changed for index in indices)
            numerator += a * b + c * d - a * c - b * d
            complete += 1
    return numerator, complete


def _panel(parameters, mechanism, seed):
    profiles = parameters["trace_profiles"]
    # Счётчики каждой таблицы индексируются как [сообщённый след][смена W].
    trace_counts = {profile: [[[0, 0], [0, 0]] for _ in _TRACES] for profile in profiles}
    selective = [[0, 0], [0, 0]]
    witness_threshold = parameters["witness_probability"]
    selection = parameters["selective_witness"]
    blocks = _blocks(parameters["regions"], parameters["agents_per_region"])
    observations = observed_changes = true_changes = complete = numerator = 0
    path = []
    history = _history(parameters, mechanism, seed)
    previous = next(history)
    path.append(sum(event.after_w << index for index, event in enumerate(previous)))
    for current in history:
        path.append(sum(event.after_w << index for index, event in enumerate(current)))
        observed = [event.witness_draw < witness_threshold for event in current]
        for event, previous_event, visible in zip(current, previous, observed, strict=True):
            changed = event.changed
            true_changes += changed
            if visible:
                observations += 1
                observed_changes += changed
                for name, profile in profiles.items():
                    reported = _reported_traces(event, previous_event, profile)
                    for index, value in enumerate(reported):
                        trace_counts[name][index][value][changed] += 1
            if mechanism == "independent_innovation":
                contact = event.raw_traces[0]
                probability = selection["agree" if contact == changed else "disagree"]
                if event.witness_draw < probability:
                    selective[contact][changed] += 1
        score, count = _cochange(current, observed, blocks)
        numerator += score
        complete += count
        previous = current

    return {
        "trace_counts": trace_counts,
        "selective_counts": selective,
        "summary": {
            "possible_transitions": parameters["steps"] * parameters["regions"] * parameters["agents_per_region"],
            "observed_transitions": observations,
            "observed_changes": observed_changes,
            "true_changes": true_changes,
            "final_W1_share": fmean(event.after_w for event in previous),
            "true_W_state_masks_after_each_window_including_warmup": path,
            "complete_blocks": complete,
            "cochange_numerator_before_division_by_two": numerator,
            "regional_cochange": numerator / (2 * complete) if complete else None,
        },
    }


def _frequencies(tables, weights):
    pooled = [
        [sum(table[trace][outcome] for table in tables) * weights[trace][outcome] for outcome in (0, 1)]
        for trace in (0, 1)
    ]
    denominator = [sum(counts) for counts in pooled]
    changed = [counts[1] for counts in pooled]
    return {
        "MARGINAL": (sum(changed) + 0.5) / (sum(denominator) + 1),
        "TRACE": [(n + 0.5) / (total + 1) for n, total in zip(changed, denominator, strict=True)],
        "weighted_transitions_by_trace": denominator,
        "weighted_changes_by_trace": changed,
    }


def _panel_brier(table, weights, frequencies):
    weighted = [[count * weight for count, weight in zip(group, units, strict=True)] for group, units in zip(table, weights, strict=True)]
    denominator = sum(map(sum, weighted))

    def risk(probabilities):
        if not denominator:
            return None
        return sum(
            no_change * probability ** 2 + change * (1 - probability) ** 2
            for (no_change, change), probability in zip(weighted, probabilities, strict=True)
        ) / denominator

    marginal = risk([frequencies["MARGINAL"]] * 2)
    trace = risk(frequencies["TRACE"])
    return {
        "observed_counts_by_trace_and_change": table,
        "brier_weight_sum": denominator,
        "MARGINAL_brier": marginal,
        "TRACE_brier": trace,
        "brier_gain": marginal - trace if marginal is not None else None,
    }


def _effect(values, seeds, bootstrap, level, margin, expected):
    result = mean_effect(values, bootstrap, level, exact=all(value == 0 for value in values))
    status = effect_status(result["interval"], margin)
    return {
        **result, "level": level, "margin": margin, "status": status, "expected_status": expected,
        "holdout_panel_values": values,
        "undefined_seeds": [seed for seed, value in zip(seeds, values, strict=True) if value is None],
        "passed": status == expected,
    }


def _comparison(train, held, seeds, bootstrap, level, margin, expected, weights=((1, 1), (1, 1))):
    frequencies = _frequencies(train, weights)
    panels = [
        {"seed": seed, **_panel_brier(counts, weights, frequencies)}
        for seed, counts in zip(seeds, held, strict=True)
    ]
    return {
        "train_probabilities": frequencies,
        "holdout_panels": panels,
        "primary": _effect([panel["brier_gain"] for panel in panels], seeds, bootstrap, level, margin, expected),
    }


def _trace_theory(parameters, mechanism, trace, profile):
    attenuation = (1 - profile["previous_join"]) * (1 - 2 * profile["flip"])
    difference = parameters["change_with_driver"] * attenuation if _TRUE_TRACE.get(mechanism) == trace else 0
    return {
        "attenuation": attenuation,
        "conditional_change_probability_difference": difference,
        "ideal_brier_gain": difference ** 2 / 4,
    }


def _selection_theory(parameters):
    p = parameters["change_innovation"]
    select = parameters["selective_witness"]
    mass = [
        [0.5 * probability * select["agree" if trace == outcome else "disagree"]
         for outcome, probability in enumerate((1 - p, p))]
        for trace in (0, 1)
    ]
    sizes = list(map(sum, mass))
    p_trace = sizes[1] / sum(sizes)
    change = [counts[1] / size for counts, size in zip(mass, sizes, strict=True)]
    return {
        "inclusion_probability": sum(sizes),
        "archived_probability_trace_1": p_trace,
        "archived_change_probabilities": change,
        "unweighted_ideal_brier_gain": (change[1] - change[0]) ** 2 * p_trace * (1 - p_trace),
        "weighted_change_probabilities": [p, p],
        "weighted_ideal_brier_gain": 0.0,
    }


def _validate(config, train_seeds, holdout_seeds):
    parameters, uncertainty = config["parameters"], config["uncertainty"]
    profiles = parameters["trace_profiles"]
    mechanisms = parameters["mechanisms"]
    if (
        parameters["regions"] != 4 or parameters["agents_per_region"] != 8
        or type(parameters["steps"]) is not int or parameters["steps"] < 1
        or len(mechanisms) != len(_MECHANISMS) or set(mechanisms) != set(_MECHANISMS)
        or set(profiles) != set(_PROFILES)
        or profiles["aligned"] != {"flip": 0, "previous_join": 0}
        or not all(0 <= profile[name] <= 1 for profile in profiles.values() for name in ("flip", "previous_join"))
        or not all(0 <= parameters[key] <= 1 for key in ("change_innovation", "change_with_driver", "witness_probability"))
        or not all(0 < parameters["selective_witness"][key] <= 1 for key in ("agree", "disagree"))
    ):
        raise ValueError("E11 regional_mechanisms: некорректные параметры генератора")
    margins = config["thresholds"]
    if (
        not train_seeds or not holdout_seeds or set(train_seeds) & set(holdout_seeds)
        or uncertainty["bootstrap_seed"] in set(train_seeds) | set(holdout_seeds)
        or uncertainty["primary_contrasts"] != 67 or not 0 < uncertainty["familywise_level"] < 1
        or uncertainty["replicates"] < 2
        or not all(isfinite(margins[key]) and margins[key] > 0 for key in ("brier_margin", "cochange_margin"))
    ):
        raise ValueError("E11 regional_mechanisms: некорректные параметры удержания или сравнений")


def run(config):
    parameters, uncertainty = config["parameters"], config["uncertainty"]
    train_seeds = list(fold_seeds(config["split"], "train"))
    holdout_seeds = list(fold_seeds(config["split"], "holdout"))
    _validate(config, train_seeds, holdout_seeds)
    bootstrap = bootstrap_indices(len(holdout_seeds), uncertainty)
    level = adjusted_level(uncertainty)
    brier_margin = config["thresholds"]["brier_margin"]
    cochange_margin = config["thresholds"]["cochange_margin"]
    scenarios, selective, stress = {}, {}, {}
    decisions = []
    for mechanism in parameters["mechanisms"]:
        train = [_panel(parameters, mechanism, seed) for seed in train_seeds]
        held = [_panel(parameters, mechanism, seed) for seed in holdout_seeds]
        profiles = {}
        for profile, specification in parameters["trace_profiles"].items():
            comparisons = {}
            for index, trace in enumerate(_TRACES):
                signal = _TRUE_TRACE.get(mechanism) == trace and profile != "blind"
                comparison = _comparison(
                    [panel["trace_counts"][profile][index] for panel in train],
                    [panel["trace_counts"][profile][index] for panel in held],
                    holdout_seeds, bootstrap, level, brier_margin, "positive" if signal else "within_margin",
                )
                comparison["theory"] = _trace_theory(parameters, mechanism, trace, specification)
                comparisons[f"TRACE_{trace}"] = comparison
                decisions.append(comparison["primary"])
            profiles[profile] = comparisons

        held_summaries = [{"seed": seed, **panel["summary"]} for seed, panel in zip(holdout_seeds, held, strict=True)]
        is_regional = mechanism in _REGIONAL
        cochange = _effect(
            [summary["regional_cochange"] for summary in held_summaries],
            holdout_seeds, bootstrap, level, cochange_margin, "positive" if is_regional else "within_margin",
        )
        decisions.append(cochange)
        scenarios[mechanism] = {
            "profiles": profiles,
            "holdout_panels": held_summaries,
            "mean_final_W1_share": fmean(summary["final_W1_share"] for summary in held_summaries),
            "aligned_regional_cochange": {
                "theoretical": parameters["change_with_driver"] ** 2 / 4 if is_regional else 0,
                "primary": cochange,
            },
        }
        if is_regional:
            stress[mechanism] = [
                panel["summary"]["true_W_state_masks_after_each_window_including_warmup"]
                for panel in (*train, *held)
            ]
        if mechanism == "independent_innovation":
            select = parameters["selective_witness"]
            inverse = ((1 / select["agree"], 1 / select["disagree"]), (1 / select["disagree"], 1 / select["agree"]))
            archive_train = [panel["selective_counts"] for panel in train]
            archive_held = [panel["selective_counts"] for panel in held]
            selective = {
                "theory": _selection_theory(parameters),
                "unweighted": _comparison(
                    archive_train, archive_held, holdout_seeds, bootstrap, level, brier_margin, "positive",
                ),
                "weighted": _comparison(
                    archive_train, archive_held, holdout_seeds, bootstrap, level, brier_margin, "within_margin", inverse,
                ),
                "inverse_weights_by_trace_and_change": inverse,
            }
            decisions.extend(selective[mode]["primary"] for mode in ("unweighted", "weighted"))
    identical = [
        left == right for left, right in zip(stress["common_shock"], stress["hidden_region_process"], strict=True)
    ]
    return {
        "component": "regional_mechanisms",
        "train_seeds": train_seeds, "holdout_seeds": holdout_seeds,
        "primary_comparisons": len(decisions),
        "scenarios": scenarios,
        "selective_witness": selective,
        "shared_stress_invariant": {
            "panel_count": len(identical), "identical_W_paths": sum(identical), "all_identical": all(identical),
        },
        "passed": all(identical) and all(item["passed"] for item in decisions),
    }
