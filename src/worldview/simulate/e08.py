"""E08/B: synthetic recovery of the family of clocks generating changes in W."""

from itertools import pairwise
from math import fsum, hypot, isfinite, sqrt
from random import Random
from statistics import fmean

from .common import bootstrap_indices, effect_status, fold_seeds, mean_effect


_SIGNAL_COLUMN = {
    "calendar": None,
    "demographic": "demographic",
    "pair_per_person": "pair_per_person",
    "pair_total": "pair_total",
    "heterogeneity": "heterogeneity",
    "hyperedge": "hyperedge",
    "memory": "memory",
    "crisis": "disruption",
    "collinear": "pair_per_person",
    "source_bias": None,
}

_M0 = ("intercept", "calendar", "region", "coverage")
_M1 = (*_M0, "demographic")
_M2 = (*_M1, "pair_per_person", "pair_total")
_M3 = (*_M2, "heterogeneity")
_M4 = (*_M3, "hyperedge")
_M5 = (*_M4, "memory")
_NESTED = {
    "M0": _M0, "M1": _M1, "M2": _M2, "M3": _M3, "M4": _M4, "M5": _M5,
    "M6": (*_M5, "disruption"),
}
_DESIGNS = {
    **_NESTED,
    "M2_per_person": (*_M1, "pair_per_person"),
    "M2_total": (*_M1, "pair_total"),
}


def _clock_increments(duration, population, flow, kstar, population_reference):
    """Integrate constant population and flow on one window."""
    flow_reference = population_reference * kstar / 2
    return (
        duration * population / population_reference,
        duration * 2 * flow / (population * kstar),
        duration * flow / flow_reference,
    )


def _panel(parameters, scenario, seed):
    rng = Random(seed)
    region = rng.randrange(2)
    memory = 0.5
    kstar = parameters["kstar"]
    population_reference = parameters["population_reference"]
    rows = []
    for _ in range(parameters["windows_per_panel"]):
        duration = rng.uniform(0.5, 2.0)
        population = rng.randint(80, 320)
        coverage = rng.uniform(0.2, 1.0)
        intensity = rng.uniform(0.3, 2.0)
        if scenario == "source_bias":
            intensity = 0.2 + 1.6 * coverage + 0.2 * intensity
        flow = population * kstar * intensity / 2
        demographic, pair_per_person, pair_total = _clock_increments(
            duration, population, flow, kstar, population_reference,
        )
        heterogeneity_share = rng.uniform(0.15, 0.85)
        if scenario == "collinear":
            heterogeneity_share = 0.5
        hyperedge = duration * rng.uniform(0.02, 1.2)
        memory = 0.55 * memory + 0.45 * rng.uniform(0.0, 1.0)
        disruption = duration * rng.uniform(0.5, 2.0) if rng.random() < 0.25 else 0.0
        row = {
            "intercept": 1.0,
            "calendar": duration,
            "region": region,
            "coverage": coverage,
            "demographic": demographic,
            "pair_per_person": pair_per_person,
            "pair_total": pair_total,
            "heterogeneity": pair_per_person * heterogeneity_share,
            "hyperedge": hyperedge,
            "memory": duration * memory,
            "disruption": disruption,
        }
        if not all(isfinite(value) for value in row.values()):
            raise ValueError("E08: nonfinite predictor")
        rows.append(row)

    signal_column = _SIGNAL_COLUMN[scenario]
    signal = parameters["signal"] * (-1 if scenario == "crisis" else 1)
    response = []
    for row in rows:
        outcome = (
            0.1 + 0.35 * row["calendar"] + 0.25 * row["region"]
            + 0.2 * (row["coverage"] - 0.5) + rng.gauss(0.0, parameters["noise_sd"])
        )
        if signal_column is not None:
            outcome += signal * row[signal_column]
        if not isfinite(outcome):
            raise ValueError("E08: nonfinite synthetic outcome")
        response.append(outcome)
    return rows, response


def _dot(left, right):
    return fsum(a * b for a, b in zip(left, right))


def _fit_ols(rows, response, columns, rank_tolerance):
    """Use scaled, twice-orthogonalized columns and retain nested design order."""
    orthogonal = []
    upper_columns = []
    retained = []
    dropped = []
    scales = []
    for name in columns:
        values = [row[name] for row in rows]
        scale = hypot(*values)
        if scale == 0:
            dropped.append(name)
            continue
        residual = [value / scale for value in values]
        projections = [0.0] * len(orthogonal)
        for _ in range(2):
            for index, direction in enumerate(orthogonal):
                projection = _dot(residual, direction)
                projections[index] += projection
                residual = [value - projection * basis for value, basis in zip(residual, direction)]
        residual_norm = hypot(*residual)
        if residual_norm <= rank_tolerance:
            dropped.append(name)
            continue
        retained.append(name)
        scales.append(scale)
        upper_columns.append([*projections, residual_norm])
        orthogonal.append([value / residual_norm for value in residual])

    projected_response = [_dot(response, direction) for direction in orthogonal]
    scaled_coefficients = [0.0] * len(retained)
    for row_index in reversed(range(len(retained))):
        later = fsum(
            upper_columns[column_index][row_index] * scaled_coefficients[column_index]
            for column_index in range(row_index + 1, len(retained))
        )
        scaled_coefficients[row_index] = (
            projected_response[row_index] - later
        ) / upper_columns[row_index][row_index]
    coefficients = {
        name: coefficient / scale
        for name, coefficient, scale in zip(retained, scaled_coefficients, scales)
    }
    return coefficients, dropped


def _panel_rmse(model, rows, outcomes):
    return sqrt(fmean(
        (outcome - fsum(coefficient * row[name] for name, coefficient in model.items())) ** 2
        for row, outcome in zip(rows, outcomes)
    ))


def _contrast(models, before, after, bootstrap, level, margin):
    improvements = [
        left - right
        for left, right in zip(
            models[before]["holdout_panel_rmse"], models[after]["holdout_panel_rmse"],
        )
    ]
    result = mean_effect(improvements, bootstrap, level, exact=not any(improvements))
    return {
        "before": before,
        "after": after,
        "margin": margin,
        "status": effect_status(result["interval"], margin),
        **result,
    }


def _scenario(config, scenario, expected, train_seeds, holdout_seeds, bootstrap):
    parameters = config["parameters"]
    train_rows, train_response = [], []
    for seed in train_seeds:
        rows, response = _panel(parameters, scenario, seed)
        train_rows.extend(rows)
        train_response.extend(response)
    holdout = [_panel(parameters, scenario, seed) for seed in holdout_seeds]

    rank_tolerance = config["thresholds"]["design_rank_tolerance"]
    models = {}
    for model, columns in _DESIGNS.items():
        coefficients, dropped = _fit_ols(train_rows, train_response, columns, rank_tolerance)
        panel_rmse = [_panel_rmse(coefficients, rows, response) for rows, response in holdout]
        if not all(isfinite(value) for value in panel_rmse):
            raise ValueError("E08: nonfinite validation score")
        models[model] = {
            "mean_holdout_rmse": fmean(panel_rmse),
            "holdout_panel_rmse": panel_rmse,
            "retained_columns": list(coefficients),
            "dropped_columns": dropped,
            "coefficients": coefficients,
        }

    margin = config["thresholds"]["rmse_margin"]
    best_error = min(models[name]["mean_holdout_rmse"] for name in _NESTED)
    selected = next(name for name in _NESTED if models[name]["mean_holdout_rmse"] <= best_error + margin)
    checks = {"expected_family_selected": selected == expected}
    if scenario == "collinear":
        checks["heterogeneity_unidentified_in_M3"] = "heterogeneity" in models["M3"]["dropped_columns"]

    level = config["uncertainty"]["level"]
    comparisons = (
        *pairwise(_NESTED),
        ("M1", "M2_per_person"),
        ("M1", "M2_total"),
        ("M2_total", "M2_per_person"),
    )
    return {
        "selected_model": selected,
        "expected_model": expected,
        "models": models,
        "contrasts": {
            f"{before}_to_{after}": _contrast(models, before, after, bootstrap, level, margin)
            for before, after in comparisons
        },
        "checks": checks,
        "passed": all(checks.values()),
    }


def run(config, _registry):
    parameters = config["parameters"]
    settings = config["uncertainty"]
    thresholds = config["thresholds"]
    continuous = [
        parameters["kstar"], parameters["population_reference"], parameters["signal"],
        parameters["noise_sd"], thresholds["design_rank_tolerance"], thresholds["rmse_margin"],
        settings["level"],
    ]
    if not all(isfinite(value) for value in continuous):
        raise ValueError("E08: nonfinite configuration parameter")
    if (
        parameters["kstar"] <= 0 or parameters["population_reference"] <= 0
        or parameters["signal"] < 0 or parameters["noise_sd"] < 0
        or not 0 < thresholds["design_rank_tolerance"] < 1 or thresholds["rmse_margin"] < 0
        or not 0 < settings["level"] < 1
        or parameters["windows_per_panel"] < 1 or settings["replicates"] < 1
    ):
        raise ValueError("E08: configuration parameter outside its sampling or fitting domain")
    train_seeds = list(fold_seeds(config["split"], "train"))
    holdout_seeds = list(fold_seeds(config["split"], "holdout"))
    if not train_seeds or not holdout_seeds or set(train_seeds).intersection(holdout_seeds):
        raise ValueError("E08: nonempty, disjoint train and holdout seeds are required")

    scenarios = parameters["scenarios"]
    if not scenarios or any(
        name not in _SIGNAL_COLUMN or expected not in _NESTED for name, expected in scenarios.items()
    ):
        raise ValueError("E08: unknown scenario or expected model")
    bootstrap = bootstrap_indices(len(holdout_seeds), settings)
    results = {
        name: _scenario(config, name, expected, train_seeds, holdout_seeds, bootstrap)
        for name, expected in scenarios.items()
    }
    return {
        "scenarios": results,
        "train_seeds": train_seeds,
        "holdout_seeds": holdout_seeds,
        "rmse_margin": thresholds["rmse_margin"],
        "passed": all(result["passed"] for result in results.values()),
    }
