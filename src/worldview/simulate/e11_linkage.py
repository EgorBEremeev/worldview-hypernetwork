"""E11/B. Ошибочное связывание записей о непрерывных носителях."""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from random import Random
from statistics import fmean

from . import e11_turnover as turnover
from .common import adjusted_level, bootstrap_indices, effect_status, fold_seeds, mean_effect


_LINKAGE_SEED_OFFSET = 20_000_000
_INFORMATIVE = ("clear", "weak", "differential")
_MECHANISMS = ("turnover", "relearning")
_OUTCOMES = ("id_turnover", "within_id_w_change")


@dataclass(frozen=True, slots=True)
class ObservedSlot:
    slot: int
    left_w: int | None
    right_w: int | None
    linked: bool | None


def _linkage_draws(parameters, seed):
    rng = Random(seed + _LINKAGE_SEED_OFFSET)
    size = parameters["regions"] * parameters["slots_per_region"]
    return tuple(tuple(rng.random() for _ in range(size)) for _ in range(parameters["steps"]))


def _observe(before, after, visibility, uniforms, specification):
    result = []
    for index, ((left, right), uniform) in enumerate(zip(visibility, uniforms, strict=True)):
        left_w = before.w[index] if left else None
        right_w = after.w[index] if right else None
        linked = None
        if left and right:
            changed = left_w != right_w
            survived = before.ids[index] == after.ids[index]
            likelihood = specification["t" if survived else "f"][changed]
            linked = uniform < likelihood
        result.append(ObservedSlot(index, left_w, right_w, linked))
    return tuple(result)


def _empty_counts():
    # Индексация наблюдаемой таблицы [класс места][G][L].
    return [[[0, 0], [0, 0]], [[0, 0], [0, 0]]]


def _accumulate_observations(counts, observed):
    for record in observed:
        if record.linked is not None:
            changed = record.left_w != record.right_w
            counts[record.slot % 2][changed][record.linked] += 1


def _link_contribution(linked, changed, method, specification):
    if method == "naive":
        return linked
    group = 0 if method == "wrong_g0" else changed
    true_positive, false_positive = specification["t"][group], specification["f"][group]
    return (linked - false_positive) / (true_positive - false_positive)


def _estimate(counts, opportunities, joint, method, specification):
    retained = changed = 0.0
    for slot_class, observations in enumerate(counts):
        for g, flags in enumerate(observations):
            for linked, count in enumerate(flags):
                total = count * _link_contribution(linked, g, method, specification) / joint[slot_class]
                retained += total
                changed += g * total
    return 1 - retained / opportunities, changed / opportunities


def _expected_contribution(survived, changed, method, specification):
    actual = specification["t" if survived else "f"][changed]
    return _link_contribution(actual, changed, method, specification)


def _analytical_bias(latent_counts, opportunities, method, specification):
    if method == "corrected":
        return 0.0, 0.0
    retained_error = changed_error = 0.0
    for surviving, groups in enumerate(latent_counts):
        for changed, count in enumerate(groups):
            error = count * (_expected_contribution(surviving, changed, method, specification) - surviving)
            retained_error += error
            changed_error += changed * error
    return -retained_error / opportunities, changed_error / opportunities


def _latents(trajectory):
    cases = {}
    for mechanism, history in trajectory.items():
        by_window = []
        counts = [[0, 0], [0, 0]]
        for before, after in zip(history, history[1:]):
            surviving = tuple(left == right for left, right in zip(before.ids, after.ids, strict=True))
            changed = tuple(left != right for left, right in zip(before.w, after.w, strict=True))
            for s, g in zip(surviving, changed, strict=True):
                counts[s][g] += 1
            by_window.append(surviving)
        cases[mechanism] = {
            "surviving_by_window": by_window,
            "state_counts_by_S_G": counts,
        }
    return cases


def _panel_case(seed, trajectory, latents, visibility, uniforms, joint, specification, name):
    methods = ("corrected", "naive", "wrong_g0") if name == "differential" else ("corrected", "naive")
    size = len(trajectory["turnover"][0].w)
    opportunities = len(uniforms) * size
    result = {}
    for mechanism in _MECHANISMS:
        history = trajectory[mechanism]
        latent = latents[mechanism]
        counts = _empty_counts()
        false_changes = missed = false_pairs = 0
        for index, (seen, u) in enumerate(zip(visibility, uniforms, strict=True)):
            before, after = history[index:index + 2]
            observed = _observe(before, after, seen, u, specification)
            _accumulate_observations(counts, observed)
            for record, surviving in zip(observed, latent["surviving_by_window"][index], strict=True):
                if record.linked is not None:
                    false_link = record.linked and not surviving
                    false_pairs += false_link
                    false_changes += false_link and record.left_w != record.right_w
                    missed += not record.linked and surviving

        latent_counts = latent["state_counts_by_S_G"]
        truth = 1 - sum(latent_counts[1]) / opportunities, latent_counts[1][1] / opportunities
        method_scores = {}
        for method in methods:
            estimates = _estimate(counts, opportunities, joint, method, specification)
            conditional_bias = _analytical_bias(latent_counts, opportunities, method, specification)
            method_scores[method] = {
                outcome: {"estimate": estimate, "raw_bias": estimate - true, "analytic_bias": expected}
                for outcome, estimate, true, expected in zip(_OUTCOMES, estimates, truth, conditional_bias, strict=True)
            }

        result[mechanism] = {
            "truth": dict(zip(_OUTCOMES, truth, strict=True)),
            "true_state_counts_by_S_G_for_validation": latent_counts,
            "observed_counts_by_slot_class_G_L": counts,
            "observed_false_positive_links": false_pairs,
            "observed_false_positive_w_changes": false_changes,
            "observed_missed_true_links": missed,
            "methods": method_scores,
        }
    return {"seed": seed, "slot_pairs": opportunities, "mechanisms": result}


def _degenerate_gate(trajectory, visibility, uniforms, specification):
    counts = {"slot_pairs": 0, "observed_boundary_records": 0, "observed_link_labels": 0}
    left_mechanism, right_mechanism = (trajectory[name] for name in _MECHANISMS)
    for index, (seen, u) in enumerate(zip(visibility, uniforms, strict=True)):
        first = _observe(*left_mechanism[index:index + 2], seen, u, specification)
        second = _observe(*right_mechanism[index:index + 2], seen, u, specification)
        if first != second:
            raise ValueError("E11 linkage: вырожденный профиль должен сохранять весь видимый поток")
        counts["slot_pairs"] += len(first)
        counts["observed_boundary_records"] += sum(
            int(record.left_w is not None) + int(record.right_w is not None) for record in first
        )
        counts["observed_link_labels"] += sum(record.linked is not None for record in first)
    return counts


def _exact_gates(parameters):
    exact = {}
    for profile in _INFORMATIVE:
        specification = {
            key: tuple(Fraction(str(value)) for value in parameters["linkage_profiles"][profile][key])
            for key in ("t", "f")
        }
        profile_result = []
        for survived in (0, 1):
            for changed in (0, 1):
                likelihood = specification["t" if survived else "f"][changed]
                # Масса двух значений L после регистрации; I=0 даёт нулевой вклад.
                joint = Fraction(7, 20)
                corrected = sum(
                    joint * probability * _link_contribution(link, changed, "corrected", specification) / joint
                    for link, probability in enumerate((1 - likelihood, likelihood))
                )
                if corrected != survived or changed * corrected != survived * changed:
                    raise ValueError("E11 linkage: точный контроль условной коррекции не пройден")
                row = {
                    "S": survived, "G": changed, "probability_L1": str(likelihood),
                    "expected_corrected_retained_contribution": str(corrected),
                    "expected_corrected_changed_contribution": str(changed * corrected),
                }
                if profile == "differential":
                    expected_wrong = _expected_contribution(survived, changed, "wrong_g0", specification)
                    row["expected_wrong_g0_retained_contribution"] = str(expected_wrong)
                profile_result.append(row)
        exact[profile] = profile_result
    return exact


def _interval(values, bootstrap, level):
    return mean_effect(values, bootstrap, level, exact=all(value == values[0] for value in values))


def _summary(panels, profile, bootstrap, family_level, descriptive_level, margin):
    methods = ("corrected", "naive", "wrong_g0") if profile == "differential" else ("corrected", "naive")
    estimators = {}
    for method in methods:
        estimators[method] = {}
        for mechanism in _MECHANISMS:
            outcomes = {}
            for outcome in _OUTCOMES:
                scores = [panel["mechanisms"][mechanism]["methods"][method][outcome] for panel in panels]
                biases = [score["raw_bias"] for score in scores]
                levels = family_level if method == "corrected" else descriptive_level
                effect = _interval(biases, bootstrap, levels)
                result = {
                    "mean_estimate": fmean(score["estimate"] for score in scores),
                    "mean_analytic_bias": fmean(score["analytic_bias"] for score in scores),
                    "raw_bias": effect,
                    "level": levels,
                    "interval_width": effect["interval"][1] - effect["interval"][0],
                }
                if method == "corrected":
                    status = effect_status(effect["interval"], margin)
                    result["primary"] = {
                        **effect, "level": levels, "margin": margin, "status": status, "passed": status == "within_margin",
                        "holdout_panel_values": biases,
                    }
                outcomes[outcome] = result
            estimators[method][mechanism] = outcomes

    false_changes = [row["mechanisms"]["turnover"]["observed_false_positive_w_changes"] for row in panels]
    positive_panels = sum(value > 0 for value in false_changes)
    return {
        "estimators": estimators,
        "truth": {
            mechanism: {
                outcome: fmean(panel["mechanisms"][mechanism]["truth"][outcome] for panel in panels)
                for outcome in _OUTCOMES
            } for mechanism in _MECHANISMS
        },
        "false_positive_observed_W_changes": {
            "mechanism": "turnover", "count": sum(false_changes), "panels": len(panels),
            "panels_with_one_or_more": positive_panels, "panel_share": positive_panels / len(panels),
        },
    }


def _clear_weak(cases, bootstrap, level):
    output = {}
    for mechanism in _MECHANISMS:
        output[mechanism] = {}
        for outcome in _OUTCOMES:
            clear, weak = (cases[profile]["estimators"]["corrected"][mechanism][outcome] for profile in ("clear", "weak"))
            paired = [
                other["mechanisms"][mechanism]["methods"]["corrected"][outcome]["raw_bias"]
                - base["mechanisms"][mechanism]["methods"]["corrected"][outcome]["raw_bias"]
                for base, other in zip(cases["clear"]["holdout_panels"], cases["weak"]["holdout_panels"], strict=True)
            ]
            output[mechanism][outcome] = {
                "weak_minus_clear_interval_width": weak["interval_width"] - clear["interval_width"],
                "weak_minus_clear_paired_corrected_bias": _interval(paired, bootstrap, level),
            }
    return output


def _validate(config, diagnostics, holdout):
    parameters, settings = config["parameters"], config["uncertainty"]
    if tuple(parameters[key] for key in ("regions", "slots_per_region", "steps", "selected_per_region",
                                          "within_cost", "cross_cost")) != (4, 8, 16, 2, 1, 2):
        raise ValueError("E11 linkage: требуется траектория смешанного графа E11 0.5.0")
    if parameters["graph_profiles"] != {"mixed": {"cross_neighbors_per_region": 1, "budget": 2}}:
        raise ValueError("E11 linkage: требуется смешанный граф с бюджетом E11 0.5.0")
    coverage = parameters["coverage_profiles"]
    high = parameters["high_regime_probability"]
    if set(coverage) != {"low", "high"} or not 0 < high < 1:
        raise ValueError("E11 linkage: требуются оба профиля покрытия и два возможных режима")
    for profile in coverage.values():
        probabilities = profile["access_probabilities"]
        if len(probabilities) != 2 or any(len(row) != 2 or not 0 < row[0] < row[1] <= 1 for row in probabilities):
            raise ValueError("E11 linkage: недопустимое покрытие класса")
        if probabilities[0] == probabilities[1] or not min(turnover._inclusion(probabilities, high, "shared")["joint"]) > 0:
            raise ValueError("E11 linkage: нужны два разных класса с положительным совместным покрытием")
    profiles = parameters["linkage_profiles"]
    if set(profiles) != {*_INFORMATIVE, "degenerate"} or profiles["degenerate"] != {"t": [0.5, 0.5], "f": [0.5, 0.5]}:
        raise ValueError("E11 linkage: требуется три информативных и один вырожденный профиль")
    for name in _INFORMATIVE:
        profile = profiles[name]
        if len(profile["t"]) != 2 or len(profile["f"]) != 2 or not all(
            0 <= f < t <= 1 for t, f in zip(profile["t"], profile["f"], strict=True)
        ):
            raise ValueError("E11 linkage: t должно превышать f в каждом слое G")
    margin = config["thresholds"]["equivalence_margin"]
    model_seeds = set(diagnostics) | set(holdout)
    random_streams = (model_seeds, {seed + 10_000_000 for seed in model_seeds},
                      {seed + _LINKAGE_SEED_OFFSET for seed in model_seeds})
    if (
        not diagnostics or not holdout or set(diagnostics) & set(holdout)
        or len(set.union(*random_streams)) != sum(map(len, random_streams))
        or settings["bootstrap_seed"] in set.union(*random_streams)
        or settings["primary_contrasts"] != 24 or not 0 < settings["familywise_level"] < 1
        or settings["replicates"] < 2 or not isfinite(margin) or margin <= 0
    ):
        raise ValueError("E11 linkage: некорректные параметры удержания, интервалов или независимых потоков")


def run(config):
    parameters, settings = config["parameters"], config["uncertainty"]
    diagnostics = list(fold_seeds(config["split"], "train"))
    holdout = list(fold_seeds(config["split"], "holdout"))
    _validate(config, diagnostics, holdout)
    exact = _exact_gates(parameters)
    bootstrap = bootstrap_indices(len(holdout), settings)
    level = adjusted_level(settings)
    descriptive_level = settings["familywise_level"]
    margin = config["thresholds"]["equivalence_margin"]
    graph = parameters["graph_profiles"]["mixed"]
    potentials = turnover._potential(parameters, graph)
    coverages = parameters["coverage_profiles"]
    profiles = parameters["linkage_profiles"]
    scenarios = {coverage: {name: {"holdout_panels": []} for name in _INFORMATIVE} for coverage in coverages}
    degenerate = {
        coverage: {"panels": 0, "slot_pairs": 0, "observed_boundary_records": 0, "observed_link_labels": 0,
                   "all_observed_streams_equal": True, "identifiable": False}
        for coverage in coverages
    }

    joint_by_coverage = {
        name: turnover._inclusion(profile["access_probabilities"], parameters["high_regime_probability"], "shared")["joint"]
        for name, profile in coverages.items()
    }
    for seeds, held in ((diagnostics, False), (holdout, True)):
        for seed in seeds:
            schedule = tuple(turnover._schedule(parameters, potentials, seed))
            trajectory, _ = turnover._trajectory(parameters, graph, schedule)
            noise = tuple(turnover._observation_draws(parameters, seed))
            uniforms = _linkage_draws(parameters, seed)
            latents = _latents(trajectory) if held else None
            for name, profile in coverages.items():
                probabilities = profile["access_probabilities"]
                visibility = tuple(turnover._visibility(parameters, probabilities, "shared", draws) for draws in noise)
                invariant = _degenerate_gate(trajectory, visibility, uniforms, profiles["degenerate"])
                degenerate[name]["panels"] += 1
                for field, count in invariant.items():
                    degenerate[name][field] += count
                if held:
                    for case in _INFORMATIVE:
                        panel = _panel_case(
                            seed, trajectory, latents, visibility, uniforms, joint_by_coverage[name], profiles[case], case,
                        )
                        scenarios[name][case]["holdout_panels"].append(panel)

    decisions = []
    clear_weak = {}
    for name, cases in scenarios.items():
        for case, result in cases.items():
            result["joint_inclusion_by_slot_class"] = joint_by_coverage[name]
            result.update(_summary(result["holdout_panels"], case, bootstrap, level, descriptive_level, margin))
            decisions.extend(
                leaf["primary"] for outcomes in result["estimators"]["corrected"].values() for leaf in outcomes.values()
            )
        clear_weak[name] = _clear_weak(cases, bootstrap, descriptive_level)

    return {
        "component": "linkage",
        "diagnostic_seeds": diagnostics, "holdout_seeds": holdout,
        "diagnostic_fold_use": "trajectory_and_degenerate_observation_gates_only",
        "primary_comparisons": len(decisions),
        "scenarios": scenarios,
        "exact_gates": exact,
        "degenerate_observed_stream_invariant": degenerate,
        "clear_weak_comparison": clear_weak,
        "passed": all(item["passed"] for item in decisions),
    }
