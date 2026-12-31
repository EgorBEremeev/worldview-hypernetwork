"""Общие операции наблюдения и оценивания для синтетических панелей."""

from math import comb, floor, fsum, hypot, sqrt
from random import Random
from statistics import mean, stdev


def is_stable(established, repeated_matches, *, minimum_matches):
    """Фиксирует одну установившуюся и независимо воспроизведённую форму."""
    return bool(established and sum(repeated_matches) >= minimum_matches)


def fold_seeds(split, fold):
    selection = split[fold]
    first_seed = selection["first_seed"]
    return range(first_seed, first_seed + selection["count"])


def bootstrap_indices(size, settings):
    sample = Random(settings["bootstrap_seed"])
    return [
        tuple(sample.randrange(size) for _ in range(size))
        for _ in range(settings["replicates"])
    ]


def _quantile(sorted_values, probability):
    index = (len(sorted_values) - 1) * probability
    lower = floor(index)
    remainder = index - lower
    if remainder == 0:
        return sorted_values[lower]
    return (1 - remainder) * sorted_values[lower] + remainder * sorted_values[lower + 1]


def percentile_interval(values, level):
    ordered = sorted(values)
    tail = (1 - level) / 2
    return [_quantile(ordered, tail), _quantile(ordered, 1 - tail)]


def mean_effect(values, indices, level, *, exact=False):
    """Интервал по удержанным панелям при фиксированной обученной модели."""
    if not values or any(value is None for value in values):
        return {"estimate": None, "interval": None, "mcse": None, "units": len(values)}
    estimate = mean(values)
    mcse = stdev(values) / sqrt(len(values)) if len(values) > 1 else None
    if exact:
        interval = [estimate, estimate]
        mcse = 0.0
    else:
        interval = percentile_interval(
            [sum(values[index] for index in sample) / len(sample) for sample in indices],
            level,
        )
    return {"estimate": estimate, "interval": interval, "mcse": mcse, "units": len(values)}


def effect_status(interval, margin):
    if interval is None:
        return "non_identifiable"
    lower, upper = interval
    if lower > margin:
        return "positive"
    if upper < -margin:
        return "negative"
    if lower >= -margin and upper <= margin:
        return "within_margin"
    return "inconclusive"


def adjusted_level(settings):
    return 1 - (1 - settings["familywise_level"]) / settings["primary_contrasts"]


def stable_probability(retention):
    """Вероятность пройти критерий воспроизведения при состоявшемся установлении."""
    p = retention["probability"]
    windows = retention["windows"]
    return sum(
        comb(windows, successes) * p**successes * (1 - p) ** (windows - successes)
        for successes in range(retention["minimum"], windows + 1)
    )


def _dot(left, right):
    return fsum(a * b for a, b in zip(left, right))


def fit_ols(rows, response, columns, rank_tolerance):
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
