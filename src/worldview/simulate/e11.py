"""E11/B. Два канала наблюдения и известные источниковые слои."""

from dataclasses import asdict, dataclass
from math import isfinite
from random import Random
from statistics import fmean

from . import e11_attrition, e11_linkage, e11_mechanism_trace, e11_regional_mechanisms, e11_turnover
from .common import adjusted_level, bootstrap_indices, effect_status, fold_seeds, mean_effect
from .poisson import poisson_sample


_CLASSES = range(2)
_STRATA = range(2)
_PHASES = range(2)
_METHODS = ("SINGLE", "POOLED", "STRAT")
_SCENARIOS = {"stable", "coverage_change", "heterogeneous_sources", "true_loss"}


@dataclass(frozen=True)
class ObservedCell:
    only_a: int
    only_b: int
    both: int

    @property
    def in_a(self):
        return self.only_a + self.both

    @property
    def in_b(self):
        return self.only_b + self.both


def _cell_rates(intensity, p_a, p_b):
    return (
        intensity * p_a * (1 - p_b),
        intensity * (1 - p_a) * p_b,
        intensity * p_a * p_b,
        intensity * (1 - p_a) * (1 - p_b),
    )


def _scenario_rates(parameters, scenario, phase, category, stratum):
    intensity = parameters["usual_stratum_intensity"]
    p_a = p_b = parameters["usual_detection"]
    if phase == 1 and category == 1:
        if scenario == "coverage_change":
            p_a = parameters["coverage_change_A"]
        elif scenario == "heterogeneous_sources":
            p_a = p_b = parameters["heterogeneous_detection"][stratum]
        elif scenario == "true_loss":
            intensity = parameters["true_loss_intensity"]
    return _cell_rates(intensity, p_a, p_b)


def _panel(parameters, scenario, seed):
    rng = Random(seed)
    observations, true_totals = [], []
    for phase in _PHASES:
        totals = [[[0, 0, 0] for _ in _STRATA] for _ in _CLASSES]
        truth = [0, 0]
        rates = [
            [_scenario_rates(parameters, scenario, phase, category, stratum) for stratum in _STRATA]
            for category in _CLASSES
        ]
        for _ in range(parameters["windows_per_phase"]):
            for category in _CLASSES:
                for stratum in _STRATA:
                    only_a, only_b, both, unseen = (poisson_sample(rate, rng) for rate in rates[category][stratum])
                    totals[category][stratum][0] += only_a
                    totals[category][stratum][1] += only_b
                    totals[category][stratum][2] += both
                    truth[category] += only_a + only_b + both + unseen
        observations.append(tuple(tuple(ObservedCell(*cell) for cell in category) for category in totals))
        true_totals.append(tuple(truth))
    return tuple(observations), tuple(true_totals)


def _pool(cells):
    return ObservedCell(
        sum(cell.only_a for cell in cells), sum(cell.only_b for cell in cells), sum(cell.both for cell in cells),
    )


def _calibrate(train_observations):
    coverage = []
    for category in _CLASSES:
        pooled = _pool([cell for panel in train_observations for cell in panel[0][category]])
        coverage.append({
            "class": category,
            "train_phase": 0,
            "matched": pooled.both,
            "seen_in_b": pooled.in_b,
            "coverage_a": pooled.both / pooled.in_b if pooled.in_b else None,
        })
    return coverage


def _chapman(cell):
    if cell.both == 0:
        return None
    return (cell.in_a + 1) * (cell.in_b + 1) / (cell.both + 1) - 1


def _class_total(cells, method, coverage_a):
    pooled = _pool(cells)
    if method == "SINGLE":
        return pooled.in_a / coverage_a if coverage_a else None
    if method == "POOLED":
        return _chapman(pooled)
    strata = [_chapman(cell) for cell in cells]
    return None if any(value is None for value in strata) else sum(strata)


def _share(totals):
    if any(value is None for value in totals) or sum(totals) == 0:
        return None
    return totals[1] / sum(totals)


def _difference(after, before):
    return after - before if after is not None and before is not None else None


def _estimate(observations, coverage_a):
    """Получает три видимые ячейки каждой фазы, класса и слоя."""
    results = {}
    for method in _METHODS:
        totals = [
            [_class_total(phase[category], method, coverage_a[category]) for category in _CLASSES]
            for phase in observations
        ]
        shares = [_share(phase) for phase in totals]
        results[method] = {
            "class_totals_by_phase": totals,
            "class_1_share_by_phase": shares,
            "change": _difference(shares[1], shares[0]),
        }
    return results


def _evaluate(seed, observations, truth, coverage_a):
    estimates = _estimate(observations, coverage_a)
    shares = [_share(phase) for phase in truth]
    true_change = _difference(shares[1], shares[0])
    for estimate in estimates.values():
        bias = _difference(estimate["change"], true_change)
        estimate.update(bias=bias, absolute_error=abs(bias) if bias is not None else None)
    return {
        "seed": seed,
        "observed_cells_by_phase_class_stratum": [
            [[asdict(cell) for cell in strata] for strata in phase] for phase in observations
        ],
        "true_class_totals_by_phase": truth,
        "true_class_1_share_by_phase": shares,
        "true_change": true_change,
        "methods": estimates,
    }


def _descriptive_mean(values):
    return fmean(values) if all(value is not None for value in values) else None


def _summary(panels, method):
    estimates = [panel["methods"][method] for panel in panels]
    return {
        "panels": len(panels),
        "undefined_estimate_seeds": [
            panel["seed"] for panel in panels if panel["methods"][method]["change"] is None
        ],
        "undefined_error_seeds": [
            panel["seed"] for panel in panels if panel["methods"][method]["absolute_error"] is None
        ],
        "mean_change": _descriptive_mean([estimate["change"] for estimate in estimates]),
        "mean_bias": _descriptive_mean([estimate["bias"] for estimate in estimates]),
        "mae": _descriptive_mean([estimate["absolute_error"] for estimate in estimates]),
    }


def _primary(config, scenario, panels, bootstrap):
    thresholds = config["thresholds"]
    level = adjusted_level(config["uncertainty"])
    comparisons = []
    if scenario == "true_loss":
        comparisons.extend((
            ("STRAT_change", [panel["methods"]["STRAT"]["change"] for panel in panels],
             thresholds["true_loss_signed_threshold"], "negative"),
            ("STRAT_bias", [panel["methods"]["STRAT"]["bias"] for panel in panels],
             thresholds["bias_margin"], "within_margin"),
        ))
    else:
        before, after = ("SINGLE", "POOLED") if scenario == "coverage_change" else ("POOLED", "STRAT")
        gains = [
            _difference(panel["methods"][before]["absolute_error"], panel["methods"][after]["absolute_error"])
            for panel in panels
        ]
        expected = "within_margin" if scenario == "stable" else "positive"
        comparisons.append((f"{before}_to_{after}_mae_gain", gains, thresholds["mae_margin"], expected))

    results = {}
    for name, values, margin, expected in comparisons:
        effect = mean_effect(values, bootstrap, level, exact=all(value == 0 for value in values))
        status = effect_status(effect["interval"], margin)
        results[name] = {
            **effect,
            "level": level,
            "margin": margin,
            "status": status,
            "expected_status": expected,
            "passed": status == expected,
            "holdout_panel_values": values,
            "undefined_seeds": [panel["seed"] for panel, value in zip(panels, values, strict=True) if value is None],
        }
    return results


def _validate(config, train_seeds, holdout_seeds):
    parameters = config["parameters"]
    probabilities = (
        parameters["usual_detection"], parameters["coverage_change_A"], *parameters["heterogeneous_detection"],
    )
    intensities = (parameters["usual_stratum_intensity"], parameters["true_loss_intensity"])
    if (
        len(parameters["scenarios"]) != len(_SCENARIOS) or set(parameters["scenarios"]) != _SCENARIOS
        or type(parameters["windows_per_phase"]) is not int or parameters["windows_per_phase"] < 1
        or len(parameters["heterogeneous_detection"]) != len(_STRATA)
        or not all(0 < probability < 1 for probability in probabilities)
        or not all(isfinite(rate) and rate > 0 for rate in intensities)
    ):
        raise ValueError("E11: некорректные параметры наблюдательного генератора")

    uncertainty = config["uncertainty"]
    thresholds = config["thresholds"]
    margins = ("mae_margin", "true_loss_signed_threshold", "bias_margin")
    if (
        uncertainty["primary_contrasts"] != 5 or not 0 < uncertainty["familywise_level"] < 1
        or uncertainty["replicates"] < 2
        or not all(0 < thresholds[key] <= 1 for key in margins)
    ):
        raise ValueError("E11: некорректные параметры сравнений или интервалов")

    if (
        not train_seeds or not holdout_seeds or set(train_seeds) & set(holdout_seeds)
        or uncertainty["bootstrap_seed"] in set(train_seeds) | set(holdout_seeds)
    ):
        raise ValueError("E11: требуются непересекающиеся потоки случайных чисел")


def run(config, _registry):
    parameters = config["parameters"]
    if "design" in parameters:
        design = parameters["design"]
        if design == "mechanism_trace":
            return e11_mechanism_trace.run(config)
        if design == "regional_mechanisms":
            return e11_regional_mechanisms.run(config)
        if design == "attrition":
            return e11_attrition.run(config)
        if design == "turnover":
            return e11_turnover.run(config)
        if design == "linkage":
            return e11_linkage.run(config)
        raise ValueError("E11: неизвестный дизайн эксперимента")
    train_seeds = list(fold_seeds(config["split"], "train"))
    holdout_seeds = list(fold_seeds(config["split"], "holdout"))
    _validate(config, train_seeds, holdout_seeds)
    bootstrap = bootstrap_indices(len(holdout_seeds), config["uncertainty"])

    results = {}
    for scenario in parameters["scenarios"]:
        calibration = _calibrate([_panel(parameters, scenario, seed)[0] for seed in train_seeds])
        coverage_a = [item["coverage_a"] for item in calibration]
        panels = [_evaluate(seed, *_panel(parameters, scenario, seed), coverage_a) for seed in holdout_seeds]
        primary = _primary(config, scenario, panels, bootstrap)
        results[scenario] = {
            "single_calibration": calibration,
            "holdout_panels": panels,
            "methods": {method: _summary(panels, method) for method in _METHODS},
            "mean_true_change": _descriptive_mean([panel["true_change"] for panel in panels]),
            "primary": primary,
            "passed": all(item["passed"] for item in primary.values()),
        }

    return {
        "component": "observation",
        "train_seeds": train_seeds,
        "holdout_seeds": holdout_seeds,
        "scenarios": results,
        "passed": all(result["passed"] for result in results.values()),
    }
