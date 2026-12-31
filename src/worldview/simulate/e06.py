"""E06/B. Межветвевые лаги при общем стимуле и покрытии."""

from dataclasses import dataclass
from math import exp, fsum, isfinite, log, log1p
from random import Random
from statistics import fmean

from .common import adjusted_level, bootstrap_indices, effect_status, fold_seeds, mean_effect
from .poisson import Observation, fit_poisson, predict_poisson


_BRANCHES = range(5)
_CYCLES = ((0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3))
_MODELS = ("BASE", "LAG_LOG", "LAG_SAT")
_RESPONSE_SEED_OFFSET = 10_000_000
_NULLS = ("independent", "common_shock", "coverage_change")
_POSITIVES = {"one_way": "LAG_LOG", "reciprocal": "LAG_LOG", "saturation": "LAG_SAT"}
_CHANNELS = {
    "observed": {"stimulus": True, "offset": True, "lag_source": "coverage_corrected_observed"},
    "full_past": {"stimulus": True, "offset": True, "lag_source": "true"},
    "without_stimulus": {"stimulus": False, "offset": True, "lag_source": "coverage_corrected_observed"},
    "without_coverage": {"stimulus": True, "offset": False, "lag_source": "raw_observed"},
}


@dataclass(frozen=True)
class Window:
    stimulus: int
    coverage: float
    true: tuple[int, ...]
    observed: tuple[int, ...]


def _schedule(parameters, scenario, rng):
    windows = parameters["windows_per_panel"]
    block_length = parameters["block_length"]
    shock_phase = rng.randrange(block_length)
    coverage_phase = rng.randrange(block_length)
    shocks = [rng.randrange(2) for _ in range((windows - 1 + shock_phase) // block_length + 1)]
    coverages = [rng.randrange(2) for _ in range((windows - 1 + coverage_phase) // block_length + 1)]
    for time in range(windows):
        stimulus = shocks[(time + shock_phase) // block_length] if scenario["shock"] else 0
        coverage = parameters["fixed_coverage"]
        if scenario["varying_coverage"]:
            coverage = parameters["varying_coverage"][coverages[(time + coverage_phase) // block_length]]
        yield stimulus, coverage


def _sat(value, half):
    return value / (value + half)


def _network_effect(parameters, mechanism, branch, past):
    if branch == 4:
        return 0.0
    if mechanism == "one_way" and branch == 1:
        return parameters["directional_coefficient"] * log1p(past[0])
    previous = past[(branch - 1) % 4]
    following = past[(branch + 1) % 4]
    if mechanism == "reciprocal":
        return parameters["reciprocal_coefficient"] * (log1p(previous) + log1p(following))
    if mechanism == "saturation":
        half = parameters["saturation_half"]
        return parameters["saturation_positive"] * _sat(previous, half) + parameters["saturation_negative"] * _sat(following, half)
    return 0.0


def _poisson_sample(rate, rng):
    # Количество единичных пуассоновских приходов до модельного времени rate.
    time = rng.expovariate(1.0)
    count = 0
    while time <= rate:
        count += 1
        time += rng.expovariate(1.0)
    return count


def _panel(parameters, scenario, seed):
    schedule = _schedule(parameters, scenario, Random(seed))
    rng = Random(seed + _RESPONSE_SEED_OFFSET)
    past = (0,) * len(_BRANCHES)
    panel = []
    for stimulus, coverage in schedule:
        generated, observed = [], []
        for branch in _BRANCHES:
            base = parameters["baseline"][branch] + parameters["shock_addition"][branch] * stimulus
            effect = _network_effect(parameters, scenario["mechanism"], branch, past)
            rate = base * exp(effect)
            if not isfinite(rate) or rate <= 0:
                raise ValueError("E06: недопустимая интенсивность генератора")
            count = _poisson_sample(rate, rng)
            generated.append(count)
            observed.append(sum(rng.random() < coverage for _ in range(count)))
        past = tuple(generated)
        panel.append(Window(stimulus, coverage, past, tuple(observed)))
    return panel


def _neighbors(cycle, branch):
    if branch == 4:
        return ()
    index = cycle.index(branch)
    return tuple(sorted((cycle[(index - 1) % 4], cycle[(index + 1) % 4])))


def _columns(neighbors, include_stimulus):
    return (
        "intercept", *(("stimulus",) if include_stimulus else ()), "own_lag",
        *(f"lag_from_{branch}" for branch in neighbors),
    )


def _branch_rows(panel, branch, neighbors, model, channel, include_stimulus, half):
    settings = _CHANNELS[channel]
    for previous, current in zip(panel, panel[1:]):
        if settings["lag_source"] == "true":
            past = previous.true
        elif settings["lag_source"] == "raw_observed":
            past = previous.observed
        else:
            past = tuple(value / previous.coverage for value in previous.observed)
        features = [1.0]
        if include_stimulus:
            features.append(float(current.stimulus))
        features.append(log1p(past[branch]))
        features.extend(_transform(model, past[neighbor], half) for neighbor in neighbors)
        yield Observation(tuple(features), current.observed[branch], log(current.coverage) if settings["offset"] else 0.0)


def _transform(model, value, half):
    if model == "LAG_SAT":
        return _sat(value, half)
    return log1p(value)


def _fit_branch(config, branch, neighbors, model, channel, include_stimulus, train, holdout):
    parameters = config["parameters"]
    half = parameters["saturation_half"]
    fit_settings = parameters["fitting"]
    train_rows = [row for panel in train for row in _branch_rows(panel, branch, neighbors, model, channel, include_stimulus, half)]
    try:
        fit = fit_poisson(
            train_rows, ridge=fit_settings["ridge"],
            gradient_tolerance=fit_settings["absolute_gradient_tolerance_per_row"],
            max_iterations=fit_settings["max_iterations"],
        )
    except ValueError as error:
        raise ValueError(f"E06: {channel}, {model}, ветвь {branch}: {error}") from error

    panel_scores = []
    predicted = []
    observed = 0
    for panel in holdout:
        scores = []
        panel_predictions = []
        for row in _branch_rows(panel, branch, neighbors, model, channel, include_stimulus, half):
            eta, mean = predict_poisson(fit.coefficients, row)
            score = row.count * eta - mean
            if not isfinite(score):
                raise ValueError("E06: неконечный удержанный счёт")
            scores.append(score)
            panel_predictions.append(mean)
            observed += row.count
        panel_scores.append(fmean(scores))
        predicted.append(fsum(panel_predictions))

    coefficients = dict(zip(_columns(neighbors, include_stimulus), fit.coefficients, strict=True))
    predicted_total = fsum(predicted)
    change = _transform(model, 3, half) - _transform(model, 2, half)
    return {
        "branch": branch,
        "coefficients": coefficients,
        "lag_effects": [
            {
                "source": neighbor,
                "target": branch,
                "coefficient": coefficients[f"lag_from_{neighbor}"],
                "rate_multiplier_at_x2": exp(coefficients[f"lag_from_{neighbor}"] * change),
            }
            for neighbor in neighbors
        ],
        "iterations": fit.iterations,
        "max_absolute_gradient_per_row": fit.gradient_per_row,
        "holdout_panel_mean_log_scores": panel_scores,
        "mean_holdout_log_score": fmean(panel_scores),
        "holdout_predicted_events": predicted_total,
        "holdout_observed_events": observed,
        "predicted_to_observed": predicted_total / observed if observed else None,
    }


def _fit_model(config, model, channel, cycle, include_stimulus, train, holdout, base=None):
    branches = []
    for branch in _BRANCHES:
        neighbors = () if model == "BASE" else _neighbors(cycle, branch)
        if base is not None and not neighbors:
            branches.append(base["branches"][branch])
        else:
            branches.append(_fit_branch(config, branch, neighbors, model, channel, include_stimulus, train, holdout))
    scores = [
        fmean(values) for values in zip(*(fit["holdout_panel_mean_log_scores"] for fit in branches), strict=True)
    ]
    return {"branches": branches, "holdout_panel_mean_log_scores": scores, "mean_holdout_log_score": fmean(scores)}


def _fit_channel(config, channel, train, holdout):
    allowed_stimulus = _CHANNELS[channel]["stimulus"]
    first = train[0][1].stimulus
    include_stimulus = allowed_stimulus and any(window.stimulus != first for panel in train for window in panel[1:])
    base = _fit_model(config, "BASE", channel, _CYCLES[0], include_stimulus, train, holdout)
    models = {
        "BASE": base,
        **{
            model: _fit_model(config, model, channel, _CYCLES[0], include_stimulus, train, holdout, base)
            for model in _MODELS[1:]
        },
    }
    return {
        "observation": _CHANNELS[channel],
        "stimulus_dropped_as_constant_on_train": allowed_stimulus and not include_stimulus,
        "models": models,
    }


def _contrast(models, before, after, bootstrap, level, margin):
    differences = [
        right - left for left, right in zip(
            models[before]["holdout_panel_mean_log_scores"], models[after]["holdout_panel_mean_log_scores"], strict=True,
        )
    ]
    result = mean_effect(differences, bootstrap, level, exact=not any(differences))
    return {"before": before, "after": after, "level": level, "margin": margin, "status": effect_status(result["interval"], margin), **result}


def _primary(config, name, models, bootstrap):
    thresholds = config["thresholds"]
    margin = thresholds["predictive_margin"]
    level = adjusted_level(config["uncertainty"])
    if name in _NULLS:
        specifications = [("BASE", model, margin, "within_margin") for model in _MODELS[1:]]
    else:
        specifications = [("BASE", _POSITIVES[name], margin, "positive")]
    if name == "saturation":
        specifications.append(("LAG_LOG", "LAG_SAT", thresholds["nonlinearity_margin"], "positive"))

    results = {}
    for before, after, threshold, expected in specifications:
        contrast = _contrast(models, before, after, bootstrap, level, threshold)
        results[f"{before}_to_{after}"] = {
            **contrast,
            "expected_status": expected,
            "passed": contrast["status"] == expected,
            "false_gain": name in _NULLS and contrast["status"] == "positive",
        }
    return results


def _describe(config, channel, bootstrap):
    level = config["uncertainty"]["familywise_level"]
    margin = config["thresholds"]["predictive_margin"]
    comparisons = (("BASE", "LAG_LOG", margin), ("BASE", "LAG_SAT", margin), (
        "LAG_LOG", "LAG_SAT", config["thresholds"]["nonlinearity_margin"],
    ))
    return {
        **channel,
        "diagnostic_contrasts": {
            f"{before}_to_{after}": _contrast(channel["models"], before, after, bootstrap, level, threshold)
            for before, after, threshold in comparisons
        },
    }


def _topology(config, channel, train, holdout, bootstrap):
    models = channel["models"]
    include_stimulus = not channel["stimulus_dropped_as_constant_on_train"]
    level = config["uncertainty"]["familywise_level"]
    margin = config["thresholds"]["predictive_margin"]
    cycles = []
    for index, cycle in enumerate(_CYCLES):
        fit = models["LAG_LOG"] if index == 0 else _fit_model(
            config, "LAG_LOG", "observed", cycle, include_stimulus, train, holdout, models["BASE"],
        )
        cycles.append({
            "cycle": list(cycle),
            "is_true_cycle": index == 0,
            "LAG_LOG": fit,
            "gain_vs_BASE": _contrast(
                {"BASE": models["BASE"], "LAG_LOG": fit}, "BASE", "LAG_LOG", bootstrap, level, margin,
            ),
        })
    return sorted(cycles, key=lambda item: item["LAG_LOG"]["mean_holdout_log_score"], reverse=True)


def _lag_covariance(panels, source, target):
    paired = [
        (previous.observed[source], current.observed[target])
        for panel in panels for previous, current in zip(panel, panel[1:])
    ]
    mean_source = fmean(left for left, _ in paired)
    mean_target = fmean(right for _, right in paired)
    return fmean((left - mean_source) * (right - mean_target) for left, right in paired)


def _validate(config, train_seeds, holdout_seeds):
    parameters = config["parameters"]
    scenarios = parameters["scenarios"]
    if set(scenarios) != {*_NULLS, *_POSITIVES} or any(
        type(item["shock"]) is not bool or type(item["varying_coverage"]) is not bool
        or item["mechanism"] not in {"none", *_POSITIVES}
        for item in scenarios.values()
    ):
        raise ValueError("E06: некорректный набор сценариев")
    if (
        type(parameters["windows_per_panel"]) is not int or parameters["windows_per_panel"] < 2
        or parameters["block_length"] != 4
        or len(parameters["baseline"]) != len(_BRANCHES)
        or len(parameters["shock_addition"]) != len(_BRANCHES)
        or len(parameters["varying_coverage"]) != 2
        or not all(0 < value <= 1 for value in (parameters["fixed_coverage"], *parameters["varying_coverage"]))
        or not all(isfinite(base) and base > 0 and isfinite(add) and base + add > 0
                   for base, add in zip(parameters["baseline"], parameters["shock_addition"], strict=True))
    ):
        raise ValueError("E06: некорректные параметры генератора")
    mechanism_parameters = (
        "directional_coefficient", "reciprocal_coefficient", "saturation_positive",
        "saturation_negative", "saturation_half",
    )
    if not all(isfinite(parameters[key]) for key in mechanism_parameters) or parameters["saturation_half"] != 2:
        raise ValueError("E06: некорректные параметры лаговых механизмов")
    fitting = parameters["fitting"]
    uncertainty = config["uncertainty"]
    margins = config["thresholds"]
    if (
        not isfinite(fitting["ridge"]) or fitting["ridge"] <= 0
        or not isfinite(fitting["absolute_gradient_tolerance_per_row"])
        or fitting["absolute_gradient_tolerance_per_row"] <= 0
        or type(fitting["max_iterations"]) is not int or fitting["max_iterations"] < 1
        or uncertainty["primary_contrasts"] != 10 or not 0 < uncertainty["familywise_level"] < 1
        or uncertainty["replicates"] < 2
        or not all(isfinite(margins[key]) and margins[key] > 0 for key in ("predictive_margin", "nonlinearity_margin"))
    ):
        raise ValueError("E06: некорректные параметры регрессии, сравнений или интервалов")
    seeds = set(train_seeds) | set(holdout_seeds)
    responses = {seed + _RESPONSE_SEED_OFFSET for seed in seeds}
    if (
        not train_seeds or not holdout_seeds or set(train_seeds) & set(holdout_seeds)
        or seeds & responses or uncertainty["bootstrap_seed"] in seeds | responses
    ):
        raise ValueError("E06: требуются непересекающиеся потоки случайных чисел")


def run(config, _registry):
    parameters = config["parameters"]
    train_seeds = list(fold_seeds(config["split"], "train"))
    holdout_seeds = list(fold_seeds(config["split"], "holdout"))
    _validate(config, train_seeds, holdout_seeds)
    bootstrap = bootstrap_indices(len(holdout_seeds), config["uncertainty"])
    results = {}
    for name, scenario in parameters["scenarios"].items():
        train = [_panel(parameters, scenario, seed) for seed in train_seeds]
        holdout = [_panel(parameters, scenario, seed) for seed in holdout_seeds]

        channels = ["observed", "full_past"]
        if name == "common_shock":
            channels.append("without_stimulus")
        if name == "coverage_change":
            channels.append("without_coverage")
        fits = {channel: _describe(config, _fit_channel(config, channel, train, holdout), bootstrap) for channel in channels}
        primary = _primary(config, name, fits["observed"]["models"], bootstrap)
        summary = {"primary": primary, "channels": fits, "passed": all(item["passed"] for item in primary.values())}
        if name in _NULLS:
            summary["holdout_lag_covariance"] = {
                "0_to_1": _lag_covariance(holdout, 0, 1),
                "1_to_0": _lag_covariance(holdout, 1, 0),
            }
        if name == "reciprocal":
            topology = _topology(config, fits["observed"], train, holdout, bootstrap)
            summary["topology_control"] = {
                "cycles_ranked_by_holdout_score": topology,
                "true_cycle_rank": next(index for index, item in enumerate(topology, 1) if item["is_true_cycle"]),
            }
        results[name] = summary

    return {
        "scenarios": results,
        "train_seeds": train_seeds,
        "holdout_seeds": holdout_seeds,
        "passed": all(summary["passed"] for summary in results.values()),
    }
