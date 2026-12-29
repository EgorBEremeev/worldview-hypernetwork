"""E03: парная опора, индивидуальный бюджет и масштабирование ожидаемого потока."""

from collections import defaultdict
from itertools import combinations, product
from math import comb, exp, floor, isfinite, log, log1p, sqrt
from random import Random
from statistics import fmean

from worldview.core import clock_rate

from .common import bootstrap_indices, effect_status, fold_seeds, mean_effect, percentile_interval


def _check_population(n):
    if isinstance(n, bool) or not isinstance(n, int) or n < 2 or n % 2:
        raise ValueError("E03: N должно быть положительным чётным числом не менее 2")


def _check_budget(contact_budget):
    if contact_budget is not None and (not isfinite(contact_budget) or contact_budget <= 0):
        raise ValueError("E03: потолок участия должен быть положительным и конечным")


def _measures(n, eligible, active, uncapped, j, cross, maximum, cv, kstar):
    return {
        "potential_pairs": comb(n, 2),
        "eligible_pairs": eligible,
        "active_pairs": active,
        "j_uncapped": uncapped,
        "j": j,
        "j_within": j - cross,
        "j_cross": cross,
        "observed_j": None,
        "j_per_person": j / n,
        "mean_degree": 2 * active / n,
        "cross_share": cross / j if j > 0 else None,
        "maximum_participation_rate": maximum,
        "participation_cv": cv,
        "effective_exposure": 2 * j / n,
        "clock_rate": clock_rate(n, j, kstar),
    }


def full_pair_metrics(n, eta, *, q, contact_budget, kstar):
    """Аналитическая сводка двух равных блоков без материализации рёбер."""
    _check_population(n)
    _check_budget(contact_budget)
    if not 0 <= eta <= 1 or not isfinite(q) or q < 0:
        raise ValueError("E03: допустимы 0 ≤ eta ≤ 1 и конечное q ≥ 0")
    half = n // 2
    within_count = 2 * comb(half, 2)
    cross_count = half**2
    raw_cross = cross_count * eta * q
    raw_j = within_count * q + raw_cross
    raw_rate = (half - 1 + eta * half) * q
    factor = min(1.0, contact_budget / raw_rate) if contact_budget and raw_rate else 1.0
    active = (within_count if q else 0) + (cross_count if eta * q else 0)
    return _measures(
        n, within_count + cross_count, active, raw_j, raw_j * factor, raw_cross * factor,
        raw_rate * factor, 0.0 if raw_rate else None, kstar,
    )


def _sparse_pair_metrics(n, rates, contact_budget, kstar):
    half = n // 2
    raw_load = [0.0] * n
    raw_j = 0.0
    raw_cross = 0.0
    active = 0
    for i, j, rate in rates:
        if rate:
            raw_load[i] += rate
            raw_load[j] += rate
            raw_j += rate
            if i < half <= j:
                raw_cross += rate
            active += 1
    load = raw_load
    realized = raw_j
    cross = raw_cross
    if contact_budget is not None and max(raw_load) > contact_budget:
        load = [0.0] * n
        realized = 0.0
        cross = 0.0
        factors = [min(1.0, contact_budget / value) if value else 1.0 for value in raw_load]
        for i, j, rate in rates:
            weight = rate * min(factors[i], factors[j])
            load[i] += weight
            load[j] += weight
            realized += weight
            if i < half <= j:
                cross += weight
        if max(load) > contact_budget + 1e-10 * contact_budget:
            raise ValueError("E03: нарушен индивидуальный потолок")
    average = 2 * realized / n
    cv = sqrt(fmean((value / average - 1) ** 2 for value in load)) if average else None
    return _measures(n, len(rates), active, raw_j, realized, cross, max(load), cv, kstar)


def summarize_pair_rates(n, rates, *, contact_budget, kstar):
    """Сводка по явной разреженной опоре с проверкой уникальности пар."""
    _check_population(n)
    _check_budget(contact_budget)
    rates = list(rates)
    seen = set()
    for i, j, rate in rates:
        if not 0 <= i < j < n or (i, j) in seen or not isfinite(rate) or rate < 0:
            raise ValueError("E03: рёбра должны быть уникальными (i<j) и иметь частоты ≥ 0")
        seen.add((i, j))
    return _sparse_pair_metrics(n, rates, contact_budget, kstar)


def block_edges(n, probability, rng):
    """Разреженная выборка Бернулли геометрическими пропусками в порядке (i,j)."""
    _check_population(n)
    if not 0 <= probability <= 1:
        raise ValueError("E03: вероятность ребра должна лежать в [0,1]")
    if probability == 0:
        return
    if probability == 1:
        yield from combinations(range(n), 2)
        return
    log_failure = log1p(-probability)
    limit = comb(n, 2)
    position = -1
    row_start = 0
    i = 0
    row_length = n - 1
    while True:
        position += 1 + floor(log1p(-rng.random()) / log_failure)
        if position >= limit:
            break
        while position >= row_start + row_length:
            row_start += row_length
            row_length -= 1
            i += 1
        yield i, i + 1 + position - row_start


def spatial_edges(coordinates, radius):
    """Соседи в евклидовом круге, найденные через смежные пространственные ячейки."""
    if not isfinite(radius) or radius <= 0:
        raise ValueError("E03: геометрический радиус должен быть положительным и конечным")
    bins = defaultdict(list)
    for i, (x, y) in enumerate(coordinates):
        cell = floor(x / radius), floor(y / radius)
        for dx, dy in product((-1, 0, 1), repeat=2):
            for j, xx, yy in bins[cell[0] + dx, cell[1] + dy]:
                if (x - xx) ** 2 + (y - yy) ** 2 <= radius**2:
                    yield j, i
        bins[cell].append((i, x, y))


def degree_limited_edges(n, offsets):
    """Два циркулянта с одним межгрупповым паросочетанием."""
    _check_population(n)
    half = n // 2
    edges = {(i, i + half) for i in range(half)}
    for start in (0, half):
        for i, distance in product(range(half), offsets):
            j = (i + distance) % half
            if i != j:
                edges.add((start + min(i, j), start + max(i, j)))
    return sorted(edges)


def _topology(name, n, seed, index, parameters):
    if name == "degree_limited":
        return degree_limited_edges(n, parameters["degree_offsets"])
    rng = Random(seed * 100000 + 10 * n + index)
    if name == "block":
        return list(block_edges(n, parameters["block_probability"], rng))
    side = sqrt(n)
    coordinates = [
        ((rng.random() + (i >= n // 2)) * side / 2, rng.random() * side)
        for i in range(n)
    ]
    return sorted(spatial_edges(coordinates, parameters["spatial_radius"]))


def _collect(settings):
    parameters = settings["parameters"]
    sizes = parameters["population_sizes"]
    topologies = parameters["topologies"]
    kstar = parameters["kstar"]
    q = parameters["q"]
    cells = defaultdict(list)
    for n in sizes:
        _check_population(n)
    for cap in parameters["budgets"].values():
        _check_budget(cap)
    for fold in ("train", "holdout"):
        fold_sizes = settings["split"][fold]["model_sizes"] if fold == "train" else sizes
        for n, (index, topology) in product(fold_sizes, enumerate(topologies)):
            stochastic = topology in parameters["stochastic_topologies"]
            seeds = fold_seeds(settings["split"], fold) if stochastic else (None,)
            for seed in seeds:
                if topology != "fully_potential":
                    edges = _topology(topology, n, seed, index, parameters)
                for eta in parameters["eta"]:
                    if topology != "fully_potential":
                        rates = [(i, j, eta * q if i < n // 2 <= j else q) for i, j in edges]
                    for budget, cap in parameters["budgets"].items():
                        if topology == "fully_potential":
                            row = full_pair_metrics(n, eta, q=q, contact_budget=cap, kstar=kstar)
                        else:
                            row = _sparse_pair_metrics(n, rates, cap, kstar)
                        cells[fold, topology, eta, budget, n].append(row)
    return cells


def _slope(x, y):
    x_mean = fmean(x)
    y_mean = fmean(y)
    return sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y)) / sum(
        (a - x_mean) ** 2 for a in x
    )


def _alpha(sizes, flows):
    if any(value <= 0 for value in flows):
        return None
    return _slope([log(n) for n in sizes], [log(value) for value in flows])


def _relative_integrations(sizes, cells, topology, budget, eta_first, eta_last):
    low = [cells["holdout", topology, eta_first, budget, n] for n in sizes]
    high = [cells["holdout", topology, eta_last, budget, n] for n in sizes]
    effects = []
    for low_panel, high_panel in zip(zip(*low), zip(*high)):
        pairs = [(left["j_per_person"], right["j_per_person"]) for left, right in zip(low_panel, high_panel)]
        effect = fmean(log(right / left) for left, right in pairs) if all(min(pair) > 0 for pair in pairs) else None
        effects.append(effect)
    return effects


def _budget_alphas(sizes, cells, topology, eta, budget):
    rows = [cells["holdout", topology, eta, budget, n] for n in sizes]
    return [_alpha(sizes, [row["j"] for row in panel]) for panel in zip(*rows)]


def _primary(settings, cells, bootstrap):
    parameters = settings["parameters"]
    sizes = parameters["population_sizes"]
    etas = parameters["eta"]
    uncertainty = settings["uncertainty"]
    level = uncertainty["level"]
    contrasts = []
    for topology in parameters["topologies"]:
        exact = topology not in parameters["stochastic_topologies"]
        for eta in etas:
            unlimited = _budget_alphas(sizes, cells, topology, eta, "unlimited")
            capped = _budget_alphas(sizes, cells, topology, eta, "capped")
            effects = [a - b if a is not None and b is not None else None for a, b in zip(unlimited, capped)]
            estimate = mean_effect(effects, bootstrap, level, exact=exact)
            estimate.update(
                name="alpha_drop", topology=topology, eta=eta, exact=exact,
                alpha_unlimited=mean_effect(unlimited, bootstrap, level, exact=exact),
                alpha_capped=mean_effect(capped, bootstrap, level, exact=exact),
            )
            _assign_status(estimate, settings["thresholds"]["alpha_drop"], uncertainty["alpha_mcse_max"])
            contrasts.append(estimate)
        for budget in parameters["budgets"]:
            effects = _relative_integrations(sizes, cells, topology, budget, min(etas), max(etas))
            estimate = mean_effect(effects, bootstrap, level, exact=exact)
            estimate.update(name="integration_log_ratio", topology=topology, budget=budget, exact=exact)
            _assign_status(estimate, log(settings["thresholds"]["integration_rate_ratio"]), uncertainty["integration_log_ratio_mcse_max"])
            contrasts.append(estimate)
    return contrasts


def _assign_status(estimate, margin, mcse_max):
    estimate["margin"] = margin
    estimate["status"] = effect_status(estimate["interval"], margin)
    if estimate["mcse"] is None and estimate["estimate"] is not None:
        estimate["status"] = "monte_carlo_insufficient"
    elif estimate["mcse"] is not None and estimate["mcse"] > mcse_max:
        estimate["status"] = "monte_carlo_insufficient"


def _shapes(name, sizes, reference, parameter):
    if name == "quadratic":
        return [log(comb(n, 2) / comb(reference, 2)) for n in sizes]
    scaled = [n / reference for n in sizes]
    if name == "saturation":
        return [2 * log(x) - log1p(parameter * x) for x in scaled]
    return [parameter * log(x) for x in scaled]


def _predict(settings, cells, bootstrap, topology, eta, budget):
    train = settings["split"]["train"]["model_sizes"]
    holdout = settings["split"]["holdout"]["model_sizes"]
    parameters = settings["parameters"]
    reference = parameters["model_reference_n"]
    fit_rows = [(n, row["j"]) for n in train for row in cells["train", topology, eta, budget, n]]
    test = [cells["holdout", topology, eta, budget, n] for n in holdout]
    panel_flows = [[row["j"] for row in panel] for panel in zip(*test)]
    if not fit_rows or any(j <= 0 for _, j in fit_rows) or any(min(js) <= 0 for js in panel_flows):
        return {"status": "non_identifiable", "models": {}, "excluded": "log_j_nonpositive_or_missing"}
    n_train, j_train = zip(*fit_rows)
    y_train = [log(j) for j in j_train]
    alpha = _alpha(n_train, j_train)
    candidates = {
        "linear": [1.0], "quadratic": [None], "free_exponent": [alpha],
        "saturation": parameters["saturation_grid"],
    }
    models = {}
    losses = {}
    for model, grid in candidates.items():
        best = None
        for parameter in grid:
            fit_shapes = _shapes(model, n_train, reference, parameter)
            log_a = fmean(y - shape for y, shape in zip(y_train, fit_shapes))
            mse = fmean((y - log_a - shape) ** 2 for y, shape in zip(y_train, fit_shapes))
            if best is None or mse < best[0]:
                best = (mse, log_a, parameter)
        mse, log_a, parameter = best
        log_predicted = [log_a + value for value in _shapes(model, holdout, reference, parameter)]
        losses[model] = [
            fmean((log(j) - pred) ** 2 for j, pred in zip(js, log_predicted))
            for js in panel_flows
        ]
        models[model] = {
            "amplitude": exp(log_a),
            "parameter": parameter,
            "train_log_rmse": sqrt(mse),
            "holdout_log_rmse": sqrt(fmean(losses[model])),
            "holdout_prediction": dict(zip(map(str, holdout), map(exp, log_predicted))),
        }
    exact = topology not in parameters["stochastic_topologies"]
    level = settings["uncertainty"]["level"]
    margin = settings["thresholds"]["prediction_log_rmse_difference"]
    for model, entry in models.items():
        improvement = models["linear"]["holdout_log_rmse"] - entry["holdout_log_rmse"]
        if exact:
            interval = [improvement, improvement]
        else:
            interval = percentile_interval([
                sqrt(fmean(losses["linear"][i] for i in sample))
                - sqrt(fmean(losses[model][i] for i in sample))
                for sample in bootstrap
            ], level)
        entry["improvement_over_linear"] = improvement
        entry["improvement_interval"] = interval
        entry["status"] = effect_status(interval, margin)
    return {"status": "evaluated", "exact": exact, "models": models}


def _summaries(cells):
    rows = []
    for (fold, topology, eta, budget, n), values in cells.items():
        estimates = {
            key: fmean(row[key] for row in values) if all(row[key] is not None for row in values) else None
            for key in values[0]
        }
        rows.append({
            "fold": fold, "topology": topology, "eta": eta, "budget": budget,
            "n": n, "panels": len(values), "metrics": estimates,
        })
    return rows


def run(settings, _registry):
    cells = _collect(settings)
    parameters = settings["parameters"]
    bootstrap = bootstrap_indices(settings["split"]["holdout"]["count"], settings["uncertainty"])
    comparisons = []
    for topology, eta, budget in product(parameters["topologies"], parameters["eta"], parameters["budgets"]):
        comparison = _predict(settings, cells, bootstrap, topology, eta, budget)
        comparison.update(topology=topology, eta=eta, budget=budget)
        comparisons.append(comparison)
    return {
        "cells": _summaries(cells),
        "uncertainty": {
            "primary_contrasts": _primary(settings, cells, bootstrap),
            "model_comparisons": comparisons,
        },
        "interpretation": "Детерминированные интервалы описательны. Модели сравниваются только на зафиксированных размерах.",
    }
