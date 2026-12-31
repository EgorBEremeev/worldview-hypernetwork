"""E07/B. Доступ, обращение и возраст искусственной памяти."""

from dataclasses import dataclass
from math import fsum, isfinite
from random import Random
from statistics import fmean

from .common import adjusted_level, bootstrap_indices, effect_status, fit_ols, fold_seeds, mean_effect


_PAIRS = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11))
_TRIPLES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11))
_RESPONSE_SEED_OFFSET = 10_000_000
_KERNELS = ("short", "long", "mixed")
_OUTCOMES = ("retained", "stable_new")
_NULL_SCENARIOS = {"no_memory", "preservation_bias", "access_without_use"}
_SCENARIOS = _NULL_SCENARIOS | {"short_memory", "long_memory", "mixed_memory", "access_loss"}

_C = ("intercept", "pair", "multi", "coverage")
_CT = (*_C, "demographic")
_CTA = (*_CT, "detected")
_CTU = (*_CTA, "used")
_CT_WITHOUT_COVERAGE = ("intercept", "pair", "multi", "demographic")
_DESIGNS = {
    "C": _C, "CT": _CT, "CTA": _CTA, "CTU": _CTU,
    **{kernel.upper(): (*_CTU, kernel) for kernel in _KERNELS},
    "CT_without_coverage": _CT_WITHOUT_COVERAGE,
    "CTA_without_coverage": (*_CT_WITHOUT_COVERAGE, "detected"),
}
_DIAGNOSTICS = (
    ("C", "CT"), ("CT", "CTA"), ("CTA", "CTU"),
    ("CT_without_coverage", "CTA_without_coverage"),
)


@dataclass(frozen=True)
class WindowInputs:
    pairs: tuple[tuple[int, int], ...]
    triples: tuple[tuple[int, int, int], ...]
    coverage: float
    age: int
    access_draw: float
    use_draw: float
    detection_draw: float
    response_draws: tuple[tuple[float, float, float], ...]


@dataclass(frozen=True)
class WindowResult:
    predictors: dict
    age: int
    accessible: bool
    retained: int
    established: int
    stable_new: int


def _panel_inputs(parameters, seed):
    features = Random(seed)
    responses = Random(seed + _RESPONSE_SEED_OFFSET)
    windows = []
    for _ in range(parameters["windows_per_panel"]):
        pairs = _PAIRS[:features.randint(0, 6)]
        triples = _TRIPLES[:features.randint(0, 4)]
        coverage = features.random()
        age = features.choice(parameters["ages"])
        access_draw, use_draw, detection_draw = features.random(), features.random(), features.random()
        response_draws = tuple(
            (responses.random(), responses.random(), responses.random())
            for _ in range(parameters["trials_per_window"])
        )
        windows.append(WindowInputs(pairs, triples, coverage, age, access_draw, use_draw, detection_draw, response_draws))
    return windows


def _exposures(age, used, half_lives):
    short = used * 2 ** (-age / half_lives["short"])
    long = used * 2 ** (-age / half_lives["long"])
    return {"short": short, "long": long, "mixed": (short + long) / 2}


def _outcomes(draws, row, memory):
    pair, multi = row["pair"], row["multi"]
    time, coverage = row["calendar"], row["coverage"]
    retain_probability = 0.28 + 0.08 * pair + 0.08 * multi + 0.06 * time + 0.12 * coverage + 0.45 * memory
    establish_probability = 0.16 + 0.08 * pair + 0.08 * multi + 0.06 * time + 0.12 * coverage + 0.50 * memory
    retained = established = stable_new = 0
    for retain_draw, establish_draw, repeat_draw in draws:
        retained += retain_draw < retain_probability
        starts = establish_draw < establish_probability
        established += starts
        stable_new += starts and repeat_draw < 0.8
    return retained, established, stable_new


def _panel(parameters, scenario, inputs):
    generator = parameters["scenarios"][scenario]["generator"]
    size = len(inputs)
    windows = []
    for index, window in enumerate(inputs):
        time = index / (size - 1)
        lost = scenario == "access_loss" and size // 3 <= index < 2 * size // 3
        accessible = window.access_draw < 0.8 and not lost
        used = accessible and window.use_draw < 0.75 and scenario != "access_without_use"
        detection_probability = window.coverage if scenario == "preservation_bias" else 0.5
        row = {
            "intercept": 1.0,
            "pair": len(window.pairs) / len(_PAIRS),
            "multi": len(window.triples) / len(_TRIPLES),
            "coverage": window.coverage,
            "calendar": time,
            "demographic": time,
            "detected": window.detection_draw < detection_probability,
            "used": used,
            **_exposures(window.age, used, parameters["half_lives"]),
        }
        memory = 0.0 if generator == "none" else row[generator]
        counts = _outcomes(window.response_draws, row, memory)
        windows.append(WindowResult(row, window.age, accessible, *counts))
    return windows


def _panel_brier(model, windows, outcome, trials):
    scores = []
    for window in windows:
        fitted = fsum(coefficient * window.predictors[name] for name, coefficient in model.items())
        p = min(1.0, max(0.0, fitted))
        y = getattr(window, outcome) / trials
        scores.append(p * p - 2 * p * y + y)
    return fmean(scores)


def _contrast(models, before, after, bootstrap, level, margin):
    differences = [
        left - right for left, right in zip(
            models[before]["holdout_panel_brier"], models[after]["holdout_panel_brier"], strict=True,
        )
    ]
    effect = mean_effect(differences, bootstrap, level, exact=not any(differences))
    return {
        "before": before,
        "after": after,
        "level": level,
        "margin": margin,
        "status": effect_status(effect["interval"], margin),
        **effect,
    }


def _fit_outcome(config, scenario, train, holdout, outcome, bootstrap):
    trials = config["parameters"]["trials_per_window"]
    rows = [window.predictors for window in train]
    response = [getattr(window, outcome) / trials for window in train]
    tolerance = config["thresholds"]["design_rank_tolerance"]
    models = {}
    for model, columns in _DESIGNS.items():
        coefficients, dropped = fit_ols(rows, response, columns, tolerance)
        scores = [_panel_brier(coefficients, panel, outcome, trials) for panel in holdout]
        models[model] = {
            "coefficients": coefficients,
            "retained_columns": list(coefficients),
            "dropped_columns": dropped,
            "mean_holdout_brier": fmean(scores),
            "holdout_panel_brier": scores,
        }

    settings = config["uncertainty"]
    margin = config["thresholds"]["brier_margin"]
    descriptive_level = settings["familywise_level"]
    contrast = config["parameters"]["scenarios"][scenario]["contrast"]
    primary = _contrast(models, "CTU", contrast.upper(), bootstrap, adjusted_level(settings), margin)
    primary["kernel_identifiable"] = contrast in models[contrast.upper()]["coefficients"]
    expected = "within_margin" if scenario in _NULL_SCENARIOS else "positive"
    comparisons = (*_DIAGNOSTICS, *(("CTU", kernel.upper()) for kernel in _KERNELS))
    return {
        "models": models,
        "primary": {**primary, "expected_status": expected, "passed": primary["status"] == expected},
        "diagnostics": {
            f"{before}_to_{after}": _contrast(models, before, after, bootstrap, descriptive_level, margin)
            for before, after in comparisons
        },
        "kernels_by_holdout_brier": sorted(
            (kernel.upper() for kernel in _KERNELS), key=lambda model: models[model]["mean_holdout_brier"],
        ),
    }


def _w(windows, trials):
    return {outcome: sum(getattr(window, outcome) for window in windows) / (len(windows) * trials) for outcome in _OUTCOMES}


def _secondary(config, scenario, holdout, baseline_w, bootstrap):
    trials = config["parameters"]["trials_per_window"]
    windows = [window for panel in holdout for window in panel]
    used = [window for window in windows if window.predictors["used"]]
    repeated_with_use = sum(window.stable_new for window in used)
    panel_w = [_w(panel, trials) for panel in holdout]
    deltas = {}
    for outcome in _OUTCOMES:
        paired = [value[outcome] - baseline[outcome] for value, baseline in zip(panel_w, baseline_w, strict=True)]
        deltas[outcome] = mean_effect(paired, bootstrap, config["uncertainty"]["familywise_level"], exact=not any(paired))

    result = {
        "objects": {
            "preserved": len(windows),
            "accessible": sum(window.accessible for window in windows),
            "used": len(used),
            "detected": sum(window.predictors["detected"] for window in windows),
        },
        "trials": len(windows) * trials,
        "retained": sum(window.retained for window in windows),
        "established": sum(window.established for window in windows),
        "stable_new": sum(window.stable_new for window in windows),
        "W": _w(windows, trials),
        "W_delta_vs_no_memory": deltas,
        "mean_used_age": fmean(window.age for window in used) if used else None,
        "stable_new_with_use": repeated_with_use,
        "mean_age_at_repeat_with_use": (
            sum((window.age + 1) * window.stable_new for window in used) / repeated_with_use
            if repeated_with_use else None
        ),
    }
    if scenario == "access_loss":
        size = len(holdout[0])
        bounds = {"before": (0, size // 3), "during": (size // 3, 2 * size // 3), "after": (2 * size // 3, size)}
        phases = {}
        for name, (start, stop) in bounds.items():
            phase = [window for panel in holdout for window in panel[start:stop]]
            phases[name] = {
                "start_index": start,
                "stop_index_exclusive": stop,
                "windows": len(phase),
                "mean_exposures": {kernel: fmean(window.predictors[kernel] for window in phase) for kernel in _KERNELS},
                "W": _w(phase, trials),
            }
        result["access_loss_phases"] = phases
    return result


def _validate(config, train_seeds, holdout_seeds):
    parameters = config["parameters"]
    uncertainty = config["uncertainty"]
    thresholds = config["thresholds"]
    if (
        parameters["population"] != 12 or parameters["ages"] != [1, 2, 4, 8]
        or parameters["half_lives"] != {"short": 1, "long": 4}
    ):
        raise ValueError("E07: требуются зафиксированные население, возрасты и периоды полураспада")
    scenarios = parameters["scenarios"]
    if set(scenarios) != _SCENARIOS or any(
        item["generator"] not in (*_KERNELS, "none") or item["contrast"] not in _KERNELS
        for item in scenarios.values()
    ):
        raise ValueError("E07: требуется заданный набор сценариев с допустимыми ядрами")
    if (
        type(parameters["windows_per_panel"]) is not int or parameters["windows_per_panel"] < 3
        or type(parameters["trials_per_window"]) is not int or parameters["trials_per_window"] < 1
        or uncertainty["primary_contrasts"] != len(_SCENARIOS) * len(_OUTCOMES)
        or not 0 < uncertainty["familywise_level"] < 1
        or not 0 < thresholds["design_rank_tolerance"] < 1
        or not isfinite(thresholds["brier_margin"]) or thresholds["brier_margin"] < 0
        or uncertainty["replicates"] < 2
    ):
        raise ValueError("E07: некорректные параметры генерации, оценивания или интервалов")
    panel_seeds = set(train_seeds) | set(holdout_seeds)
    response_seeds = {seed + _RESPONSE_SEED_OFFSET for seed in panel_seeds}
    if (
        not train_seeds or not holdout_seeds or set(train_seeds) & set(holdout_seeds)
        or panel_seeds & response_seeds or uncertainty["bootstrap_seed"] in panel_seeds | response_seeds
    ):
        raise ValueError("E07: требуются непересекающиеся потоки случайных чисел")


def run(config, _registry):
    parameters = config["parameters"]
    train_seeds = list(fold_seeds(config["split"], "train"))
    holdout_seeds = list(fold_seeds(config["split"], "holdout"))
    _validate(config, train_seeds, holdout_seeds)
    bootstrap = bootstrap_indices(len(holdout_seeds), config["uncertainty"])
    train_inputs = [_panel_inputs(parameters, seed) for seed in train_seeds]
    holdout_inputs = [_panel_inputs(parameters, seed) for seed in holdout_seeds]
    trials = parameters["trials_per_window"]
    baseline_w = [_w(_panel(parameters, "no_memory", inputs), trials) for inputs in holdout_inputs]

    results = {}
    for scenario, specification in parameters["scenarios"].items():
        train = [window for inputs in train_inputs for window in _panel(parameters, scenario, inputs)]
        holdout = [_panel(parameters, scenario, inputs) for inputs in holdout_inputs]
        outcomes = {
            name: _fit_outcome(config, scenario, train, holdout, name, bootstrap)
            for name in _OUTCOMES
        }
        results[scenario] = {
            "generator": specification["generator"],
            "outcomes": outcomes,
            "secondary_holdout": _secondary(config, scenario, holdout, baseline_w, bootstrap),
            "passed": all(result["primary"]["passed"] for result in outcomes.values()),
        }
    return {
        "scenarios": results,
        "train_seeds": train_seeds,
        "holdout_seeds": holdout_seeds,
        "passed": all(result["passed"] for result in results.values()),
    }
