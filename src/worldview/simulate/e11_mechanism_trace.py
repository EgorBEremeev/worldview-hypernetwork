"""E11/B. Бинарный след контакта при диффузии и инновации."""

from dataclasses import dataclass
from math import isfinite
from random import Random
from statistics import fmean

from .common import adjusted_level, bootstrap_indices, effect_status, fold_seeds, mean_effect


@dataclass(frozen=True)
class Transition:
    mentor: int
    before: int
    after: int
    trace: int
    witnessed: bool


@dataclass(frozen=True)
class Panel:
    trace_contacts: tuple[int, int]
    observed_transitions: tuple[int, int]
    observed_changes: tuple[int, int]
    all_changes: int
    final_orientation_1: int


def _history(parameters, mechanism, error, seed):
    rng = Random(seed)
    learners = parameters["learners"]
    orientations = tuple(index % 2 for index in range(learners))
    for _ in range(parameters["steps"]):
        transitions = []
        for before in orientations:
            mentor = rng.randrange(2)
            change_draw, trace_draw, witness_draw = rng.random(), rng.random(), rng.random()
            opposite = mentor != before
            if mechanism == "innovation":
                change = change_draw < parameters["change_innovation"]
            else:
                change = opposite and change_draw < parameters["change_diffusion"]
            trace = opposite ^ (trace_draw < error)
            witnessed = witness_draw < parameters["witness_probability"]
            transitions.append(Transition(mentor, before, before ^ change, int(trace), witnessed))
        yield transitions
        orientations = tuple(item.after for item in transitions)


def _panel(parameters, mechanism, error, seed):
    contacts, observed, changed = [0, 0], [0, 0], [0, 0]
    all_changes = 0
    for step in _history(parameters, mechanism, error, seed):
        for event in step:
            change = event.before != event.after
            contacts[event.trace] += 1
            all_changes += change
            if event.witnessed:
                observed[event.trace] += 1
                changed[event.trace] += change
    return Panel(tuple(contacts), tuple(observed), tuple(changed), all_changes, sum(event.after for event in step))


def _frequency(changes, transitions):
    return (changes + 0.5) / (transitions + 1)


def _fit(observations):
    counts = [sum(observed[trace] for observed, _ in observations) for trace in (0, 1)]
    changes = [sum(changed[trace] for _, changed in observations) for trace in (0, 1)]
    marginal = _frequency(sum(changes), sum(counts))
    conditional = [_frequency(change, count) for change, count in zip(changes, counts, strict=True)]
    return {"MARGINAL": marginal, "TRACE": conditional, "transitions_by_trace": counts, "changes_by_trace": changes}


def _brier(probabilities, observed, changed):
    size = sum(observed)
    if size == 0:
        return None
    return sum(
        changes * (1 - p) ** 2 + (count - changes) * p ** 2
        for p, count, changes in zip(probabilities, observed, changed, strict=True)
    ) / size


def _score_panel(seed, panel, frequencies, learners):
    observed, changed = panel.observed_transitions, panel.observed_changes
    contacts = sum(panel.trace_contacts)
    missing = contacts - sum(observed)
    witnessed_changes = sum(changed)
    marginal = _brier([frequencies["MARGINAL"]] * 2, observed, changed)
    trace = _brier(frequencies["TRACE"], observed, changed)
    return {
        "seed": seed,
        "contacts_by_reported_trace": panel.trace_contacts,
        "observed_transitions_by_trace": observed,
        "observed_changes_by_trace": changed,
        "unobserved_transitions": missing,
        "unobserved_changes": panel.all_changes - witnessed_changes,
        "true_changes": panel.all_changes,
        "final_orientation_1_share": panel.final_orientation_1 / learners,
        "MARGINAL_brier": marginal,
        "TRACE_brier": trace,
        "brier_gain": marginal - trace if marginal is not None else None,
    }


def _theory(parameters, mechanism, error):
    if mechanism == "innovation":
        p0 = p1 = parameters["change_innovation"]
    else:
        p0 = error * parameters["change_diffusion"]
        p1 = (1 - error) * parameters["change_diffusion"]
    difference = p1 - p0
    return {
        "change_probability_trace_0": p0,
        "change_probability_trace_1": p1,
        "conditional_probability_difference": difference,
        "marginal_change_probability": (p0 + p1) / 2,
        "ideal_brier_gain": difference ** 2 / 4,
    }


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _secondary(panels):
    contacts = sum(sum(panel["contacts_by_reported_trace"]) for panel in panels)
    observed = sum(sum(panel["observed_transitions_by_trace"]) for panel in panels)
    observed_changes = sum(sum(panel["observed_changes_by_trace"]) for panel in panels)
    unseen_changes = sum(panel["unobserved_changes"] for panel in panels)
    missing = contacts - observed
    return {
        "contacts_with_reported_trace": contacts,
        "observed_transitions": observed,
        "unobserved_transitions": missing,
        "observed_changes": observed_changes,
        "unobserved_changes": unseen_changes,
        "observed_change_rate": _ratio(observed_changes, observed),
        "unobserved_change_rate": _ratio(unseen_changes, missing),
        "true_change_rate": _ratio(observed_changes + unseen_changes, contacts),
        "mean_final_orientation_1_share": fmean(panel["final_orientation_1_share"] for panel in panels),
        "mean_holdout_brier": {
            model: fmean(panel[f"{model}_brier"] for panel in panels) if all(sum(panel["observed_transitions_by_trace"]) for panel in panels) else None
            for model in ("MARGINAL", "TRACE")
        },
    }


def _validate(config, train_seeds, holdout_seeds):
    parameters = config["parameters"]
    uncertainty = config["uncertainty"]
    margin = config["thresholds"]["brier_margin"]
    if (
        parameters["learners"] != 12 or type(parameters["learners"]) is not int
        or type(parameters["steps"]) is not int or parameters["steps"] < 1
        or parameters["trace_errors"] != [0.0, 0.25, 0.5]
        or len(parameters["mechanisms"]) != 2 or set(parameters["mechanisms"]) != {"innovation", "diffusion"}
        or not all(0 <= parameters[key] <= 1 for key in ("change_innovation", "change_diffusion", "witness_probability"))
    ):
        raise ValueError("E11 mechanism_trace: некорректные параметры генератора")
    if (
        not train_seeds or not holdout_seeds or set(train_seeds) & set(holdout_seeds)
        or uncertainty["bootstrap_seed"] in set(train_seeds) | set(holdout_seeds)
        or uncertainty["primary_contrasts"] != 6 or not 0 < uncertainty["familywise_level"] < 1
        or uncertainty["replicates"] < 2 or not isfinite(margin) or margin <= 0
    ):
        raise ValueError("E11 mechanism_trace: некорректные параметры удержания или сравнений")


def run(config):
    parameters = config["parameters"]
    train_seeds = list(fold_seeds(config["split"], "train"))
    holdout_seeds = list(fold_seeds(config["split"], "holdout"))
    _validate(config, train_seeds, holdout_seeds)
    uncertainty = config["uncertainty"]
    bootstrap = bootstrap_indices(len(holdout_seeds), uncertainty)
    level = adjusted_level(uncertainty)
    margin = config["thresholds"]["brier_margin"]
    scenarios = {}
    for mechanism in parameters["mechanisms"]:
        for error in parameters["trace_errors"]:
            train = [_panel(parameters, mechanism, error, seed) for seed in train_seeds]
            frequencies = _fit([(panel.observed_transitions, panel.observed_changes) for panel in train])
            panels = [
                _score_panel(seed, _panel(parameters, mechanism, error, seed), frequencies, parameters["learners"])
                for seed in holdout_seeds
            ]
            gains = [panel["brier_gain"] for panel in panels]
            effect = mean_effect(gains, bootstrap, level, exact=all(gain == 0 for gain in gains))
            status = effect_status(effect["interval"], margin)
            expected = "positive" if mechanism == "diffusion" and error < 0.5 else "within_margin"
            scenarios[f"{mechanism}_e{error:g}"] = {
                "mechanism": mechanism,
                "trace_error": error,
                "theory": _theory(parameters, mechanism, error),
                "train_probabilities": frequencies,
                "holdout_panels": panels,
                "holdout_summary": _secondary(panels),
                "primary": {
                    **effect, "level": level, "margin": margin, "status": status, "expected_status": expected,
                    "undefined_seeds": [panel["seed"] for panel in panels if panel["brier_gain"] is None],
                    "passed": status == expected,
                },
            }
    return {
        "component": "mechanism_trace",
        "train_seeds": train_seeds,
        "holdout_seeds": holdout_seeds,
        "scenarios": scenarios,
        "passed": all(result["primary"]["passed"] for result in scenarios.values()),
    }
