"""E04: устойчивые формы при контроле сети, бюджета контактов и состава ролей."""

from collections import Counter, defaultdict
from itertools import product
from random import Random
from statistics import fmean

from worldview.core import heterogeneity

from .common import (
    adjusted_level, bootstrap_indices, effect_status, fold_seeds, is_stable, mean_effect,
    percentile_interval, stable_probability,
)


def contact_edges(n, offsets):
    """Фиксированная неориентированная кольцевая сеть."""
    return sorted({
        (min(i, j), max(i, j))
        for i, d in product(range(n), offsets)
        if i != (j := (i + d) % n)
    })


def _quotas(n, signatures, distribution, dominant_share):
    if distribution == "balanced":
        if n % signatures:
            raise ValueError("E04: равные квоты должны быть целыми")
        return [n // signatures] * signatures
    dominant = int(n * dominant_share)
    if dominant != n * dominant_share or (n - dominant) % (signatures - 1):
        raise ValueError("E04: неравные квоты должны быть целыми")
    return [dominant] + [(n - dominant) // (signatures - 1)] * (signatures - 1)


def role_assignment(quotas, mixing, shuffle_rng, symmetry_rng, *, minority_stride):
    """Перестановки с заданными квотами на одном и том же кольце."""
    contiguous = [role for role, count in enumerate(quotas) for _ in range(count)]
    n = len(contiguous)
    if mixing == "independent":
        shuffle_rng.shuffle(contiguous)
        return contiguous
    if mixing == "assortative":
        layout = contiguous
    elif mixing == "disassortative":
        if len(set(quotas)) == 1:
            layout = list(range(len(quotas))) * quotas[0]
        else:
            layout = [0] * n
            minority = contiguous[quotas[0]:]
            if n % minority_stride or len(minority) != n // minority_stride:
                raise ValueError("E04: разреженная раскладка не соответствует квотам")
            layout[::minority_stride] = minority
    else:
        raise ValueError(f"E04: неизвестный режим смешивания {mixing}")
    shift = symmetry_rng.randrange(n)
    sign = -1 if symmetry_rng.randrange(2) else 1
    return [layout[(sign * i + shift) % n] for i in range(n)]


def cross_contact_count(edges, roles):
    return sum(roles[i] != roles[j] for i, j in edges)


def _thresholds(parameters, mechanism, signatures):
    proposal = parameters["proposal"]
    establishment = parameters["establishment"]
    same = (proposal["same"], establishment["same"])
    if mechanism == "null":
        cross = (proposal["cross_null"], establishment["cross_null"])
    elif mechanism == "compatibility":
        cross = (proposal["cross_alternative"], establishment["cross_compatibility"])
    else:
        cross = (
            proposal["cross_alternative"],
            establishment["cross_falling_by_signature_count"][str(signatures)],
        )
    return same, cross


def _panel(parameters, edges, seed):
    n = parameters["population_size"]
    retention = parameters["retention"]
    retention_p = retention["probability"]
    rng = Random(seed * 100 + 90)
    marks = []
    for _ in edges:
        initiative, establishment = rng.random(), rng.random()
        durable = is_stable(
            True, [rng.random() < retention_p for _ in range(retention["windows"])],
            minimum_matches=retention["minimum"],
        )
        marks.append((initiative, establishment, durable))
    stable_sets = {}
    for signatures, mechanism in product(parameters["role_signature_counts"], parameters["mechanisms"]):
        probabilities = _thresholds(parameters, mechanism, signatures)
        stable_sets[signatures, mechanism] = [
            [lasting and u < p and v < r for u, v, lasting in marks] for p, r in probabilities
        ]
    results = {}
    compositions = product(parameters["role_signature_counts"], parameters["role_distribution"])
    entire_null_outcome = None
    for j, (signatures, distribution) in enumerate(compositions):
        quotas = _quotas(n, signatures, distribution, parameters["dominant_share"])
        h = heterogeneity(quotas)
        for mixing in parameters["mixing"]:
            roles = role_assignment(
                quotas, mixing, Random(seed * 100 + 2 * j), Random(seed * 100 + 2 * j + 1),
                minority_stride=parameters["minority_stride"],
            )
            if Counter(roles) != dict(enumerate(quotas)):
                raise ValueError("E04: нарушена ролевая квота")
            types = [tuple(sorted((roles[i], roles[k]))) for i, k in edges]
            contacts = Counter(types)
            cross = [a != b for a, b in types]
            exposures = [len(edges) - sum(cross), sum(cross)]
            for mechanism in parameters["mechanisms"]:
                same_forms, different_forms = stable_sets[signatures, mechanism]
                successes = [0, 0]
                for distinct, same, different in zip(cross, same_forms, different_forms):
                    successes[distinct] += different if distinct else same
                if mechanism == "null":
                    if entire_null_outcome is None:
                        entire_null_outcome = sum(successes)
                    elif sum(successes) != entire_null_outcome:
                        raise ValueError("E04: исход нулевого механизма изменился при смене ролей")
                results[signatures, distribution, mixing, mechanism] = (h, exposures, successes, contacts)
    return results


def _total_rate(row):
    _, exposures, successes, _ = row
    return sum(successes) / sum(exposures)


def _spread(panel, signatures, distribution, mechanism):
    return (
        _total_rate(panel[signatures, distribution, "disassortative", mechanism])
        - _total_rate(panel[signatures, distribution, "assortative", mechanism])
    )


def _mixing_diagnostics(holdout, compositions, thresholds):
    diagnostics = []
    gap = thresholds["mixing_adjacent_gap"]
    for r, balance in compositions:
        adjacent = [[], []]
        for panel in holdout:
            cross_shares = []
            for mixing in ("assortative", "independent", "disassortative"):
                exposures = panel[r, balance, mixing, "null"][1]
                cross_shares.append(exposures[1] / sum(exposures))
            adjacent[0].append(cross_shares[1] - cross_shares[0])
            adjacent[1].append(cross_shares[2] - cross_shares[1])
        passed = sum(min(a, b) + 1e-12 >= gap for a, b in zip(*adjacent))
        share = passed / len(holdout)
        diagnostics.append({
            "role_signatures": r, "role_distribution": balance,
            "mean_adjacent_differences": [fmean(values) for values in adjacent],
            "minimum_adjacent_differences": [min(values) for values in adjacent],
            "passing_panels": passed, "total_panels": len(holdout), "passing_share": share,
            "passed": share >= thresholds["mixing_minimum_pass_share"],
        })
    return diagnostics


def _primary(holdout, compositions, mixing, settings, bootstrap):
    thresholds = settings["thresholds"]
    max_r = max(r for r, _ in compositions)
    falling_compositions = [item for item in compositions if item[0] == max_r]
    effects = {
        "null_mixing_spread": (
            [fmean(_spread(panel, r, b, "null") for r, b in compositions) for panel in holdout],
            thresholds["null_margin_per_contact"], compositions,
        ),
        "compatibility_mixing_spread_minus_null": (
            [
                fmean(_spread(panel, r, b, "compatibility") - _spread(panel, r, b, "null") for r, b in compositions)
                for panel in holdout
            ],
            thresholds["positive_margin_per_contact"], compositions,
        ),
        "null_mixing_spread_minus_falling_at_max_r": (
            [
                fmean(_spread(panel, r, b, "null") - _spread(panel, r, b, "falling_compatibility") for r, b in falling_compositions)
                for panel in holdout
            ],
            thresholds["falling_margin_per_contact"], falling_compositions,
        ),
    }
    diagnostics = {(item["role_signatures"], item["role_distribution"]): item["passed"] for item in mixing}
    output = {}
    for name, (values, margin, relevant_compositions) in effects.items():
        result = mean_effect(values, bootstrap, adjusted_level(settings["uncertainty"]))
        result["margin"] = margin
        if all(diagnostics[item] for item in relevant_compositions):
            result["status"] = effect_status(result["interval"], margin)
        else:
            result["status"] = "mixing_contrast_insufficient"
        output[name] = result
    return output


def _summaries(holdout, parameters):
    n = parameters["population_size"]
    summaries = []
    for key in holdout[0]:
        r, distribution, mixing, mechanism = key
        observations = [panel[key] for panel in holdout]
        contacts = Counter()
        for row in observations:
            contacts.update(row[3])
        average_forms = fmean(sum(row[2]) for row in observations)
        summaries.append({
            "role_signatures": r, "role_distribution": distribution, "mixing": mixing, "mechanism": mechanism,
            "n": n, "j": sum(observations[0][1]) * parameters["edge_frequency"],
            "h": observations[0][0],
            "contacts_by_role": {f"{a},{b}": count / len(holdout) for (a, b), count in sorted(contacts.items())},
            "different_role_exposure_share": fmean(row[1][1] / sum(row[1]) for row in observations),
            "stable_forms": average_forms,
            "forms_per_contact": fmean(_total_rate(row) for row in observations),
            "forms_per_person": average_forms / n,
        })
    return summaries


def _pool(panel, keys):
    contacts_same = contacts_cross = forms_same = forms_cross = 0
    for key in keys:
        _, exposure, success, _ = panel[key]
        contacts_same += exposure[0]
        contacts_cross += exposure[1]
        forms_same += success[0]
        forms_cross += success[1]
    return contacts_same, contacts_cross, forms_same, forms_cross


def _pool_rows(rows, indices):
    return [sum(rows[index][k] for index in indices) for k in range(4)]


def _conditional_rates(totals):
    contacts_same, contacts_cross, forms_same, forms_cross = totals
    return (
        forms_same / contacts_same if contacts_same else None,
        forms_cross / contacts_cross if contacts_cross else None,
    )


def _gamma(totals):
    same, cross = _conditional_rates(totals)
    return cross / same if same and cross is not None else None


def _secondary(holdout, settings, bootstrap, mixing):
    parameters = settings["parameters"]
    level = settings["uncertainty"]["secondary_level"]
    signatures = parameters["role_signature_counts"]
    all_indices = tuple(range(len(holdout)))
    gamma = []
    curves = []
    for mechanism in parameters["mechanisms"]:
        balanced_counts = []
        h_values = []
        for r in signatures:
            keys = [
                (r, balance, mode, mechanism)
                for balance, mode in product(parameters["role_distribution"], parameters["mixing"])
            ]
            rows = [_pool(panel, keys) for panel in holdout]
            totals = _pool_rows(rows, all_indices)
            samples = [_gamma(_pool_rows(rows, indices)) for indices in bootstrap]
            undefined = sum(value is None for value in samples)
            estimate = _gamma(totals)
            gamma.append({
                "mechanism": mechanism, "role_signatures": r, "gamma": estimate,
                "same_role_rate": _conditional_rates(totals)[0],
                "different_role_rate": _conditional_rates(totals)[1],
                "contacts_by_role_difference": totals[:2],
                "stable_forms_by_role_difference": totals[2:],
                "interval": percentile_interval(samples, level) if not undefined else None,
                "undefined_replication_share": undefined / len(samples),
                "status": "evaluated" if estimate is not None and not undefined else "non_identifiable",
            })
            balanced = [key for key in keys if key[1] == "balanced"]
            balanced_counts.append([_pool(panel, balanced) for panel in holdout])
            h_values.append(holdout[0][balanced[0]][0])

        cross_share = parameters["standard_cross_share"]

        def return_curve(indices):
            rates = [_conditional_rates(_pool_rows(rows, indices)) for rows in balanced_counts]
            if any(None in pair for pair in rates):
                return None
            return [(1 - cross_share) * same + cross_share * cross for same, cross in rates]

        def curvature(indices):
            curve = return_curve(indices)
            if curve is None:
                return None
            low_slope = (curve[1] - curve[0]) / (h_values[1] - h_values[0])
            high_slope = (curve[2] - curve[1]) / (h_values[2] - h_values[1])
            return high_slope - low_slope

        estimates = [curvature(indices) for indices in bootstrap]
        curves.append({
            "mechanism": mechanism, "balanced_h": h_values, "fixed_cross_share": cross_share,
            "standardized_rates": return_curve(all_indices),
            "slope_difference": curvature(all_indices),
            "interval": None if None in estimates else percentile_interval(estimates, level),
        })

    peak_rates = [
        [_total_rate(panel[r, "balanced", "independent", "falling_compatibility"]) for panel in holdout]
        for r in signatures
    ]

    def peak(indices):
        left, middle, right = [fmean(rates[i] for i in indices) for rates in peak_rates]
        return middle - max(left, right)

    interval = percentile_interval([peak(indices) for indices in bootstrap], level)
    margin = settings["thresholds"]["interior_peak_margin_per_contact"]
    valid_peak = all(row["passed"] for row in mixing if row["role_distribution"] == "balanced")
    return {
        "conditional_gamma": gamma, "curves_at_fixed_contact_mix": curves,
        "interior_peak": {
            "estimate": peak(all_indices), "interval": interval, "margin": margin,
            "status": effect_status(interval, margin) if valid_peak else "mixing_contrast_insufficient",
        },
    }


def _risk_models(train, holdout, parameters):
    modes = ("pooled", "same_vs_different", "different_by_role_count")
    output = {}
    for mechanism in parameters["mechanisms"]:
        def category(mode, same, r):
            if mode == "pooled":
                return "pooled"
            if same:
                return "same"
            if mode == "same_vs_different":
                return "different"
            return f"different_{r}"

        def model_counts(panels, mode):
            totals = defaultdict(lambda: [0, 0])
            for panel in panels:
                for key, row in panel.items():
                    r, _, _, current_mechanism = key
                    if current_mechanism == mechanism:
                        for index in range(2):
                            counts = totals[category(mode, index == 0, r)]
                            counts[0] += row[1][index]
                            counts[1] += row[2][index]
            return totals

        scores = {}
        for mode in modes:
            training = model_counts(train, mode)
            evaluation = model_counts(holdout, mode)
            probabilities = {key: (s + 1) / (e + 2) for key, (e, s) in training.items()}
            squared_error = 0.0
            exposure = 0
            for key, (e, s) in evaluation.items():
                probability = probabilities.get(key, 0.5)
                squared_error += s * (1 - probability) ** 2 + (e - s) * probability**2
                exposure += e
            scores[mode] = {"holdout_brier": squared_error / exposure, "probabilities": probabilities}
        output[mechanism] = scores
    return output


def run(settings, _registry):
    parameters = settings["parameters"]
    n = parameters["population_size"]
    edges = contact_edges(n, parameters["ring_offsets"])
    expected_degree = 2 * len(parameters["ring_offsets"])
    if Counter(vertex for edge in edges for vertex in edge) != dict.fromkeys(range(n), expected_degree):
        raise ValueError("E04: нарушена регулярность сети")
    train = [_panel(parameters, edges, seed) for seed in fold_seeds(settings["split"], "train")]
    holdout = [_panel(parameters, edges, seed) for seed in fold_seeds(settings["split"], "holdout")]
    bootstrap = bootstrap_indices(len(holdout), settings["uncertainty"])
    compositions = list(product(parameters["role_signature_counts"], parameters["role_distribution"]))
    mixing = _mixing_diagnostics(holdout, compositions, settings["thresholds"])
    return {
        "cells": _summaries(holdout, parameters),
        "contact_graph": {
            "n": n, "edges": len(edges), "degree": expected_degree,
            "expected_flow": len(edges) * parameters["edge_frequency"],
        },
        "mixing_diagnostics": mixing,
        "risk_model_diagnostics": _risk_models(train, holdout, parameters),
        "expected_retention_probability": stable_probability(parameters["retention"]),
        "uncertainty": {
            "primary_contrasts": _primary(holdout, compositions, mixing, settings, bootstrap),
            **_secondary(holdout, settings, bootstrap, mixing),
        },
    }
