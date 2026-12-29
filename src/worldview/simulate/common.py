"""Общие операции наблюдения и оценивания для синтетических панелей."""

from math import comb, floor, sqrt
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
