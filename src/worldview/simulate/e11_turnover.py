"""E11/B. Оборот идентичностей и переосвоение W при ограниченных встречах."""

from dataclasses import dataclass
from math import isfinite
from random import Random
from statistics import fmean

from .common import adjusted_level, bootstrap_indices, effect_status, fold_seeds, mean_effect


_MECHANISMS = ("turnover", "relearning")
_OUTCOMES = ("id_turnover", "within_id_w_change")
_OBSERVATION_MODES = ("shared", "independent")
_WEIGHTS = ("joint", "marginal_product")
_OBSERVATION_SEED_OFFSET = 10_000_000


@dataclass(frozen=True, slots=True)
class Boundary:
    ids: tuple[int, ...]
    w: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Step:
    selected: tuple[int, ...]
    encounters: tuple[tuple[int, int, int], ...]
    used_time: tuple[int, ...]
    proposal_count: int
    blocked_by_budget: int


def _initial(size):
    return Boundary(tuple(range(size)), tuple(index % 2 for index in range(size)))


def _potential(parameters, graph):
    regions, width = parameters["regions"], parameters["slots_per_region"]
    within, cross = parameters["within_cost"], parameters["cross_cost"]
    edges = []
    for region in range(regions):
        start = region * width
        for position in range(width):
            receiver = start + position
            edges.extend((receiver, start + donor, within) for donor in range(width) if donor != position)
            edges.extend(
                (receiver, ((region + distance) % regions) * width + position, cross)
                for distance in range(1, graph["cross_neighbors_per_region"] + 1)
            )
    return tuple(edges)


def _schedule(parameters, potentials, seed):
    rng = Random(seed)
    width, regions = parameters["slots_per_region"], parameters["regions"]
    selected_count = parameters["selected_per_region"]
    for _ in range(parameters["steps"]):
        selected = tuple(
            slot for region in range(regions)
            for slot in rng.sample(range(region * width, (region + 1) * width), selected_count)
        )
        selected_set = set(selected)
        ranked = list(potentials)
        rng.shuffle(ranked)
        yield selected, [edge for edge in ranked if edge[0] in selected_set]


def _realize(selected, proposals, potential, size, budget):
    received = set()
    encounters = []
    used = [0] * size
    candidates = blocked = 0
    for receiver, donor, cost in proposals:
        edge = (receiver, donor, cost)
        if edge not in potential:
            continue
        candidates += 1
        if receiver in received:
            continue
        if used[receiver] + cost > budget or used[donor] + cost > budget:
            blocked += 1
            continue
        encounters.append(edge)
        received.add(receiver)
        used[receiver] += cost
        used[donor] += cost
    return Step(selected, tuple(encounters), tuple(used), candidates, blocked)


def _advance(before, selected, encounters, ordinal, *, replace_ids):
    w = list(before.w)
    for receiver, donor, _ in encounters:
        w[receiver] = before.w[donor]
    ids = list(before.ids)
    if replace_ids:
        for index in selected:
            ids[index] = ordinal * len(ids) + index
    return Boundary(tuple(ids), tuple(w))


def _truth(before, after):
    same_id = tuple(a == b for a, b in zip(before.ids, after.ids, strict=True))
    changed = tuple(same and a != b for same, a, b in zip(same_id, before.w, after.w, strict=True))
    return same_id, changed


def _trajectory(parameters, graph, schedule):
    size = parameters["regions"] * parameters["slots_per_region"]
    width = parameters["slots_per_region"]
    budget = graph["budget"]
    potential = set(_potential(parameters, graph))
    turnover, relearning = [_initial(size)], [_initial(size)]
    records = []
    for ordinal, (selected, proposals) in enumerate(schedule, 1):
        chosen = set(selected)
        quota = parameters["selected_per_region"]
        if len(chosen) != len(selected) or any(
            sum(slot // width == region for slot in chosen) != quota for region in range(parameters["regions"])
        ) or any(not 0 <= slot < size for slot in chosen):
            raise ValueError("E11 turnover: нарушен отбор слотов без возвращения по регионам")
        step = _realize(selected, proposals, potential, size, budget)
        new_turnover = _advance(turnover[-1], selected, step.encounters, ordinal, replace_ids=True)
        new_relearning = _advance(relearning[-1], selected, step.encounters, ordinal, replace_ids=False)

        checked_time = [0] * size
        receivers = set()
        for edge in step.encounters:
            receiver, donor, cost = edge
            expected_cost = parameters["within_cost"] if receiver // width == donor // width else parameters["cross_cost"]
            if edge not in potential or receiver not in selected or receiver in receivers or cost != expected_cost:
                raise ValueError("E11 turnover: реализованная встреча нарушает граф, роль получателя или стоимость")
            checked_time[receiver] += cost
            checked_time[donor] += cost
            receivers.add(receiver)
        if tuple(checked_time) != step.used_time or max(checked_time) > budget:
            raise ValueError("E11 turnover: нарушен общий бюджет времени слота")
        prior_w = relearning[-1].w
        donors = {receiver: donor for receiver, donor, _ in step.encounters}
        expected_w = tuple(prior_w[donors.get(index, index)] for index in range(size))
        if new_turnover.w != new_relearning.w or new_relearning.w != expected_w:
            raise ValueError("E11 turnover: нарушено обновление W из снимка начала окна")
        same_turnover, changed_turnover = _truth(turnover[-1], new_turnover)
        same_relearning, _ = _truth(relearning[-1], new_relearning)
        if any(changed_turnover) or not all(same_relearning) or (
            {index for index, same in enumerate(same_turnover) if not same} != chosen
        ):
            raise ValueError("E11 turnover: нарушена непрерывность идентичностей")
        turnover.append(new_turnover)
        relearning.append(new_relearning)
        records.append(step)
    return {"turnover": turnover, "relearning": relearning}, records


def _observation_draws(parameters, seed):
    rng = Random(seed + _OBSERVATION_SEED_OFFSET)
    regions = parameters["regions"]
    size = regions * parameters["slots_per_region"]
    for _ in range(parameters["steps"]):
        regimes = tuple((rng.random(), rng.random()) for _ in range(regions))
        witnesses = tuple((rng.random(), rng.random()) for _ in range(size))
        yield regimes, witnesses


def _inclusion(coverage, high_probability, mode):
    marginals = tuple((1 - high_probability) * low + high_probability * high for low, high in coverage)
    products = tuple(value ** 2 for value in marginals)
    joint = (
        tuple((1 - high_probability) * low ** 2 + high_probability * high ** 2 for low, high in coverage)
        if mode == "shared" else products
    )
    return {"marginal": marginals, "joint": joint, "marginal_product": products}


def _visibility(parameters, coverage, mode, draws):
    regions, witnesses = draws
    high = parameters["high_regime_probability"]
    width = parameters["slots_per_region"]
    regimes = tuple((a < high, (a if mode == "shared" else b) < high) for a, b in regions)
    mask = []
    for index, (left, right) in enumerate(witnesses):
        regime_left, regime_right = regimes[index // width]
        slot_class = index % 2
        mask.append((left < coverage[slot_class][regime_left], right < coverage[slot_class][regime_right]))
    return tuple(mask)


def _boundary_observation(boundary, visibility, side):
    return tuple(
        (identity, w) if mask[side] else None
        for identity, w, mask in zip(boundary.ids, boundary.w, visibility, strict=True)
    )


def _estimate(left, right, inclusion):
    size = len(left)
    survivors = changes = 0.0
    for index, (before, after) in enumerate(zip(left, right, strict=True)):
        if before is not None and after is not None and before[0] == after[0]:
            weight = 1 / inclusion[index % 2]
            survivors += weight
            changes += weight * (before[1] != after[1])
    return 1 - survivors / size, changes / size


def _analytic_bias(same_id, changed, joint, assumed):
    multipliers = tuple(actual / used - 1 for actual, used in zip(joint, assumed, strict=True))
    size = len(same_id)
    return (
        -sum(value * multipliers[index % 2] for index, value in enumerate(same_id)) / size,
        sum(value * multipliers[index % 2] for index, value in enumerate(changed)) / size,
    )


def _panel_observation(parameters, coverage, mode, trajectory, draws):
    inclusion = _inclusion(coverage, parameters["high_regime_probability"], mode)
    steps = parameters["steps"]
    size = parameters["regions"] * parameters["slots_per_region"]
    totals = {
        mechanism: {"truth": [0.0, 0.0], "methods": {
            method: {"estimate": [0.0, 0.0], "analytic_bias": [0.0, 0.0]} for method in _WEIGHTS
        }} for mechanism in _MECHANISMS
    }
    matched_counts = dict.fromkeys(_MECHANISMS, 0)
    matched_changes = dict.fromkeys(_MECHANISMS, 0)
    left_count = right_count = both_count = 0
    for start, tape in enumerate(draws):
        visibility = _visibility(parameters, coverage, mode, tape)
        left_count += sum(left for left, _ in visibility)
        right_count += sum(right for _, right in visibility)
        both_count += sum(left and right for left, right in visibility)
        for mechanism in _MECHANISMS:
            before, after = trajectory[mechanism][start:start + 2]
            left = _boundary_observation(before, visibility, 0)
            right = _boundary_observation(after, visibility, 1)
            same, changed = _truth(before, after)
            for a, b in zip(left, right, strict=True):
                if a is not None and b is not None and a[0] == b[0]:
                    matched_counts[mechanism] += 1
                    matched_changes[mechanism] += a[1] != b[1]
            result = totals[mechanism]
            result["truth"][0] += 1 - sum(same) / size
            result["truth"][1] += sum(changed) / size
            for method in _WEIGHTS:
                estimate = _estimate(left, right, inclusion[method])
                bias = _analytic_bias(same, changed, inclusion["joint"], inclusion[method])
                for index in range(len(_OUTCOMES)):
                    result["methods"][method]["estimate"][index] += estimate[index]
                    result["methods"][method]["analytic_bias"][index] += bias[index]

    output = {}
    for mechanism, summary in totals.items():
        truth = {outcome: total / steps for outcome, total in zip(_OUTCOMES, summary["truth"], strict=True)}
        methods = {}
        for method, row in summary["methods"].items():
            outcomes = {}
            for index, outcome in enumerate(_OUTCOMES):
                estimate = row["estimate"][index] / steps
                bias = estimate - truth[outcome]
                analytic = row["analytic_bias"][index] / steps
                outcomes[outcome] = {
                    "estimate": estimate, "raw_bias": bias, "analytic_bias": analytic, "centered_bias": bias - analytic,
                }
            methods[method] = outcomes
        output[mechanism] = {
            "truth": truth, "observed_matching_ids": matched_counts[mechanism],
            "observed_matching_ids_with_w_change": matched_changes[mechanism], "methods": methods,
        }

    return {
        "visibility_counts": {"left": left_count, "right": right_count, "both": both_count,
                              "slot_pairs": steps * size},
        "mechanisms": output,
    }


def _trajectory_summary(parameters, graph, trajectory, records):
    width = parameters["slots_per_region"]
    size = width * parameters["regions"]
    cross = sum(receiver // width != donor // width for step in records for receiver, donor, _ in step.encounters)
    encounters = sum(len(step.encounters) for step in records)
    changed_w = [
        sum(before != after for before, after in zip(first.w, second.w, strict=True)) / size
        for first, second in zip(trajectory["relearning"], trajectory["relearning"][1:])
    ]
    return {
        "budget": graph["budget"],
        "potential_edges": len(_potential(parameters, graph)),
        "selected_slots": sum(len(step.selected) for step in records),
        "eligible_proposals": sum(step.proposal_count for step in records),
        "rejected_by_budget_before_first_success": sum(step.blocked_by_budget for step in records),
        "realized_encounters": encounters,
        "within_region_encounters": encounters - cross,
        "cross_region_encounters": cross,
        "total_endpoint_time": sum(sum(step.used_time) for step in records),
        "max_slot_time": max(max(step.used_time) for step in records),
        "selected_without_encounter": sum(len(step.selected) - len(step.encounters) for step in records),
        "mean_true_w_change_among_all_slots": fmean(changed_w),
        "w1_counts_by_boundary": [sum(boundary.w) for boundary in trajectory["relearning"]],
        "slot_w_masks_by_boundary": [
            sum(value << index for index, value in enumerate(boundary.w))
            for boundary in trajectory["relearning"]
        ],
    }


def _interval(values, bootstrap, level):
    return mean_effect(values, bootstrap, level, exact=all(value == values[0] for value in values))


def _summary(panels, bootstrap, level, descriptive_level, margin):
    models = {}
    for method in _WEIGHTS:
        mechanisms = {}
        for mechanism in _MECHANISMS:
            outcomes = {}
            for outcome in _OUTCOMES:
                records = [panel["mechanisms"][mechanism]["methods"][method][outcome] for panel in panels]
                errors = [row["raw_bias"] for row in records]
                expected = [row["analytic_bias"] for row in records]
                centered = [row["centered_bias"] for row in records]
                primary = _interval(centered, bootstrap, level)
                status = effect_status(primary["interval"], margin)
                raw = primary if errors == centered else _interval(errors, bootstrap, level)
                lower, upper = primary["interval"]
                outcomes[outcome] = {
                    "mean_estimate": fmean(row["estimate"] for row in records),
                    "mean_analytic_bias": fmean(expected),
                    "raw_bias": raw,
                    "primary": {
                        **primary, "level": level, "margin": margin, "status": status, "passed": status == "within_margin",
                        "interval_width": upper - lower,
                        "interval_contains_zero": lower <= 0 <= upper,
                    },
                }
            mechanisms[mechanism] = outcomes
        models[method] = mechanisms

    paired = {}
    for mechanism in _MECHANISMS:
        paired[mechanism] = {}
        for outcome in _OUTCOMES:
            paired_bias = []
            expected_difference = []
            for panel in panels:
                methods = panel["mechanisms"][mechanism]["methods"]
                product, joint = (methods[method][outcome] for method in ("marginal_product", "joint"))
                paired_bias.append(product["raw_bias"] - joint["raw_bias"])
                expected_difference.append(product["analytic_bias"] - joint["analytic_bias"])
            paired[mechanism][outcome] = {
                **_interval(paired_bias, bootstrap, descriptive_level),
                "mean_analytic_bias_difference": fmean(expected_difference),
            }
    return {
        "estimators": models,
        "paired_weight_bias_marginal_minus_joint": paired,
        "truth": {
            mechanism: {
                outcome: fmean(panel["mechanisms"][mechanism]["truth"][outcome] for panel in panels)
                for outcome in _OUTCOMES
            } for mechanism in _MECHANISMS
        },
        "visibility": {
            "mean_left_share": fmean(panel["visibility_counts"]["left"] / panel["visibility_counts"]["slot_pairs"] for panel in panels),
            "mean_right_share": fmean(panel["visibility_counts"]["right"] / panel["visibility_counts"]["slot_pairs"] for panel in panels),
            "mean_both_share": fmean(panel["visibility_counts"]["both"] / panel["visibility_counts"]["slot_pairs"] for panel in panels),
            "panels_without_observed_within_id_w_change": {
                mechanism: sum(not panel["mechanisms"][mechanism]["observed_matching_ids_with_w_change"] for panel in panels)
                for mechanism in _MECHANISMS
            },
            "mean_observed_matching_ids_with_w_change": {
                mechanism: fmean(panel["mechanisms"][mechanism]["observed_matching_ids_with_w_change"] for panel in panels)
                for mechanism in _MECHANISMS
            },
            "mean_observed_matching_ids": {
                mechanism: fmean(panel["mechanisms"][mechanism]["observed_matching_ids"] for panel in panels)
                for mechanism in _MECHANISMS
            },
        },
    }


def _exact_gates():
    from collections import Counter
    from fractions import Fraction
    from itertools import combinations, product

    def enumerate_case(orientations, independent):
        before = Boundary(tuple(range(4)), orientations)
        counts = Counter()
        for selected in combinations(range(4), 2):
            donors = product(range(4), repeat=2) if independent else [tuple((index + 1) % 4 for index in selected)]
            for pair in donors:
                encounters = tuple((receiver, donor, 1) for receiver, donor in zip(selected, pair, strict=True))
                first = _advance(before, selected, encounters, 1, replace_ids=True)
                second = _advance(before, selected, encounters, 1, replace_ids=False)
                if first.w != second.w:
                    raise ValueError("E11 turnover: точный контроль путей W не пройден")
                counts[sum(first.w)] += 1
        total = counts.total()
        law = [Fraction(counts[index], total) for index in range(5)]
        mean = sum((Fraction(index, 4) - Fraction(1, 2)) * probability for index, probability in enumerate(law))
        variance = sum((Fraction(index, 4) - Fraction(1, 2) - mean) ** 2 * p for index, p in enumerate(law))
        return law, mean, variance

    expected_law = [Fraction(1, 24), Fraction(1, 4), Fraction(5, 12), Fraction(1, 4), Fraction(1, 24)]
    cases = (
        ("independent_donors", (0, 1, 0, 1), True, Fraction(5, 96)),
        ("cyclic_alternating", (0, 1, 0, 1), False, Fraction(1, 12)),
        ("cyclic_blocked", (0, 0, 1, 1), False, Fraction(1, 24)),
    )
    output = {}
    for name, w, independent, expected_variance in cases:
        law, mean, variance = enumerate_case(w, independent)
        if mean != 0 or variance != expected_variance or (independent and law != expected_law):
            raise ValueError("E11 turnover: точный контроль закона перехода не пройден")
        output[name] = {
            "probabilities_by_new_W1_count": list(map(str, law)), "mean_change_share": str(mean),
            "variance_change_share": str(variance), "passed": True,
        }
    return output


def _validate(config, diagnostics, holdout):
    parameters = config["parameters"]
    regions, width, selected, steps = (parameters[key] for key in ("regions", "slots_per_region", "selected_per_region", "steps"))
    if (
        any(type(value) is not int for value in (regions, width, selected, steps))
        or regions < 4 or steps < 1 or selected < 1 or 4 * selected != width
    ):
        raise ValueError("E11 turnover: нужны не менее четырёх регионов и выбор четверти слотов")
    within, cross = (parameters[key] for key in ("within_cost", "cross_cost"))
    if (
        type(within) is not int or type(cross) is not int or not 0 < within < cross
        or set(parameters["graph_profiles"]) != {"local", "mixed"}
    ):
        raise ValueError("E11 turnover: некорректная стоимость контактов или набор графов")
    for name, graph in parameters["graph_profiles"].items():
        neighbors, budget = graph["cross_neighbors_per_region"], graph["budget"]
        if (
            type(neighbors) is not int or type(budget) is not int
            or not 0 <= neighbors < regions or budget < 0
            or (name == "local" and neighbors != 0) or (name == "mixed" and neighbors == 0)
        ):
            raise ValueError("E11 turnover: некорректный региональный граф или бюджет")
    high = parameters["high_regime_probability"]
    coverage = parameters["coverage_profiles"]
    if set(coverage) != {"low", "high"} or not 0 < high < 1:
        raise ValueError("E11 turnover: требуются два профиля покрытия и два возможных режима")
    for profile in coverage.values():
        probabilities = profile["access_probabilities"]
        if len(probabilities) != 2 or any(len(row) != 2 or not 0 < row[0] < row[1] <= 1 for row in probabilities):
            raise ValueError("E11 turnover: нужны положительные покрытия обоих режимов каждого класса")
        if probabilities[0] == probabilities[1]:
            raise ValueError("E11 turnover: классы доступа должны различаться")
    settings = config["uncertainty"]
    margin = config["thresholds"]["equivalence_margin"]
    model_seeds = set(diagnostics) | set(holdout)
    observation_seeds = {seed + _OBSERVATION_SEED_OFFSET for seed in model_seeds}
    if (
        not diagnostics or not holdout or set(diagnostics) & set(holdout)
        or model_seeds & observation_seeds or settings["bootstrap_seed"] in model_seeds | observation_seeds
        or settings["primary_contrasts"] != 64 or not 0 < settings["familywise_level"] < 1 or settings["replicates"] < 2
        or not isfinite(margin) or margin <= 0
    ):
        raise ValueError("E11 turnover: некорректные параметры удержания, интервалов или независимых потоков")


def _graph_summary(panels):
    keys = (
        "selected_slots", "eligible_proposals", "realized_encounters", "within_region_encounters",
        "cross_region_encounters", "rejected_by_budget_before_first_success", "total_endpoint_time",
        "selected_without_encounter", "mean_true_w_change_among_all_slots",
    )
    return {
        "budget": panels[0]["budget"],
        "potential_edges": panels[0]["potential_edges"],
        "max_slot_time": max(panel["max_slot_time"] for panel in panels),
        **{f"holdout_mean_{key}" if not key.startswith("mean_") else f"holdout_{key}":
           fmean(panel[key] for panel in panels) for key in keys},
    }


def _coverage_comparison(scenarios):
    comparison = {}
    for graph, cases in scenarios.items():
        modes = {}
        for mode in _OBSERVATION_MODES:
            low, high = (cases[coverage][mode] for coverage in ("low", "high"))
            outcomes = {}
            for method in _WEIGHTS:
                outcomes[method] = {}
                for mechanism in _MECHANISMS:
                    outcomes[method][mechanism] = {
                        outcome: (
                            high["estimators"][method][mechanism][outcome]["primary"]["interval_width"]
                            - low["estimators"][method][mechanism][outcome]["primary"]["interval_width"]
                        )
                        for outcome in _OUTCOMES
                    }
            modes[mode] = {
                "high_minus_low_mean_both_visible_share": high["visibility"]["mean_both_share"] - low["visibility"]["mean_both_share"],
                "high_minus_low_interval_widths": outcomes,
            }
        comparison[graph] = modes
    return comparison


def run(config):
    parameters, settings = config["parameters"], config["uncertainty"]
    diagnostic_seeds = list(fold_seeds(config["split"], "train"))
    holdout_seeds = list(fold_seeds(config["split"], "holdout"))
    _validate(config, diagnostic_seeds, holdout_seeds)
    exact = _exact_gates()
    margin, level = config["thresholds"]["equivalence_margin"], adjusted_level(settings)
    descriptive_level = settings["familywise_level"]
    bootstrap = bootstrap_indices(len(holdout_seeds), settings)
    graph_profiles = parameters["graph_profiles"]
    coverage_profiles = parameters["coverage_profiles"]
    largest = max(graph_profiles.values(), key=lambda graph: graph["cross_neighbors_per_region"])
    union = _potential(parameters, largest)
    results = {
        graph: {coverage: {mode: {"holdout_panels": []} for mode in _OBSERVATION_MODES}
                for coverage in coverage_profiles}
        for graph in graph_profiles
    }
    dynamics = {name: {"diagnostic_panels": [], "holdout_panels": []} for name in graph_profiles}

    for seeds, within_holdout in ((diagnostic_seeds, False), (holdout_seeds, True)):
        fold = "holdout_panels" if within_holdout else "diagnostic_panels"
        for seed in seeds:
            schedule = tuple(_schedule(parameters, union, seed))
            draws = tuple(_observation_draws(parameters, seed)) if within_holdout else []
            for name, graph in graph_profiles.items():
                trajectory, steps = _trajectory(parameters, graph, schedule)
                audit = _trajectory_summary(parameters, graph, trajectory, steps)
                dynamics[name][fold].append({"seed": seed, **audit})
                if within_holdout:
                    for coverage, specification in coverage_profiles.items():
                        probabilities = specification["access_probabilities"]
                        for mode in _OBSERVATION_MODES:
                            observed = _panel_observation(parameters, probabilities, mode, trajectory, draws)
                            results[name][coverage][mode]["holdout_panels"].append({"seed": seed, **observed})

    decisions = []
    for graph, coverages in results.items():
        dynamics[graph]["summary"] = _graph_summary(dynamics[graph]["holdout_panels"])
        for coverage, modes in coverages.items():
            probabilities = coverage_profiles[coverage]["access_probabilities"]
            for mode, result in modes.items():
                result["inclusion_by_slot_class"] = _inclusion(coverage=probabilities, high_probability=parameters["high_regime_probability"], mode=mode)
                result.update(_summary(result["holdout_panels"], bootstrap, level, descriptive_level, margin))
                decisions.extend(
                    leaf["primary"] for mechanisms in result["estimators"].values()
                    for outcomes in mechanisms.values() for leaf in outcomes.values()
                )
    mixed = dynamics["mixed"]["holdout_panels"]
    local = dynamics["local"]["holdout_panels"]
    graph_comparison = {}
    for key in ("realized_encounters", "cross_region_encounters", "selected_without_encounter",
                "total_endpoint_time", "mean_true_w_change_among_all_slots"):
        paired = [other[key] - base[key] for base, other in zip(local, mixed, strict=True)]
        graph_comparison[key] = _interval(paired, bootstrap, descriptive_level)

    history_count = (len(diagnostic_seeds) + len(holdout_seeds)) * len(graph_profiles)
    step_count = history_count * parameters["steps"]
    slot_step_count = step_count * parameters["regions"] * parameters["slots_per_region"]
    encounter_count = sum(
        panel["realized_encounters"]
        for graph in dynamics.values() for fold in ("diagnostic_panels", "holdout_panels") for panel in graph[fold]
    )
    return {
        "component": "turnover",
        "diagnostic_seeds": diagnostic_seeds, "holdout_seeds": holdout_seeds,
        "diagnostic_fold_use": "trajectory_gates_only",
        "primary_comparisons": len(decisions),
        "exact_gates": exact,
        "gates": {
            "all_trajectory_invariants_passed": True,
            "graph_panel_histories": history_count,
            "graph_panel_steps": step_count,
            "check_counts": {
                "selection_quota_and_uniqueness_by_step": step_count,
                "encounter_in_potential": encounter_count,
                "selected_receiver_unique_per_step_and_cost_valid": encounter_count,
                "shared_endpoint_budget_and_accounting_per_slot": slot_step_count,
                "paired_slot_W_equals_prior_donor_or_unchanged": slot_step_count,
                "turnover_only_selected_IDs_replace_and_retained_W_is_fixed": slot_step_count,
                "relearning_all_IDs_retained": slot_step_count,
            },
            "turnover_true_replacement_share": parameters["selected_per_region"] / parameters["slots_per_region"],
            "turnover_true_within_id_w_change": 0.0,
            "relearning_true_replacement_share": 0.0,
        },
        "dynamics_by_graph": dynamics,
        "scenarios": results,
        "coverage_comparison": _coverage_comparison(results),
        "paired_graph_mixed_minus_local": graph_comparison,
        "passed": all(item["passed"] for item in decisions),
    }
