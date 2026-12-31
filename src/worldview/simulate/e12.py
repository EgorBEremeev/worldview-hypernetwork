"""E12/B. Внутренний максимум устойчивого образования мод."""

from dataclasses import dataclass
from itertools import product
from math import exp, expm1, fsum, isfinite, log1p
from random import Random
from statistics import fmean

from .common import adjusted_level, bootstrap_indices, fold_seeds, mean_effect


_FAMILIES = ("LINEAR", "SATURATION", "HUMP_EXP", "HUMP_RAT")
_PARAMETER_NAMES = {
    "LINEAR": (), "SATURATION": ("kappa",), "HUMP_EXP": ("kappa", "b"), "HUMP_RAT": ("kappa", "c", "q"),
}
_NULLS = {"linear", "saturation", "preservation_bias"}
_ALTERNATIVES = {"exponential_moderate", "exponential_high", "rational"}


@dataclass(frozen=True)
class Cell:
    eta: float
    diversity: float
    detection: float


@dataclass(frozen=True)
class Counts:
    born: int
    stable: int
    observed: int


@dataclass(frozen=True)
class Shape:
    family: str
    parameters: tuple[float, ...]

    def value(self, eta, diversity, max_diversity):
        if self.family == "LINEAR":
            return eta * diversity / max_diversity
        k = self.parameters[0] * diversity
        formed = -expm1(-k * eta)
        if self.family == "HUMP_EXP":
            return formed * exp(-self.parameters[1] * eta)
        if self.family == "HUMP_RAT":
            _, c, q = self.parameters
            return formed / (1 + c * eta) ** q
        return formed

    def interior(self, diversity):
        if self.family == "HUMP_EXP":
            kappa, b = self.parameters
            return b > _exp_threshold(kappa * diversity)
        if self.family == "HUMP_RAT":
            kappa, c, q = self.parameters
            return q > _rat_threshold(kappa * diversity, c)
        return False

    def maximizer(self, diversity):
        if not self.interior(diversity):
            return 1.0
        if self.family == "HUMP_EXP":
            kappa, b = self.parameters
            k = kappa * diversity
            return log1p(k / b) / k
        kappa, c, q = self.parameters
        k = kappa * diversity
        # Знак производной меняется один раз, когда убывающий порог для q пересекает q.
        left, right = 0.0, 1.0
        for _ in range(55):
            mid = (left + right) / 2
            if k * (1 + c * mid) > q * c * expm1(k * mid):
                left = mid
            else:
                right = mid
        return (left + right) / 2


@dataclass(frozen=True)
class Fit:
    shape: Shape
    amplitude: float
    train_brier: float


def _exp_threshold(k):
    return k / expm1(k)


def _rat_threshold(k, c):
    return _exp_threshold(k) * (1 + 1 / c)


def _true_profile(parameters, scenario):
    if scenario["formation"] == "linear":
        return Shape("LINEAR", ()), 0.8
    kappa = parameters["true_kappa"]
    if scenario["retention"] == "exponential":
        return Shape("HUMP_EXP", (kappa, scenario["b"])), 1.0
    if scenario["retention"] == "rational":
        return Shape("HUMP_RAT", (kappa, scenario["c"], scenario["q"])), 1.0
    return Shape("SATURATION", (kappa,)), 1.0


def _cells(parameters, scenario, etas):
    nominal = parameters["usual_detection"]
    slope = parameters["preservation_slope"] if scenario["biased_observation"] else 0
    return [Cell(eta, diversity, nominal * exp(-slope * eta)) for diversity in parameters["diversities"] for eta in etas]


def _probabilities(parameters, scenario, cell):
    eta, d = cell.eta, cell.diversity
    if scenario["formation"] == "linear":
        born = 0.8 * eta * d / max(parameters["diversities"])
    else:
        born = 1 - exp(-parameters["true_kappa"] * d * eta)
    kept = 1.0
    if scenario["retention"] == "exponential":
        kept = exp(-scenario["b"] * eta)
    elif scenario["retention"] == "rational":
        kept = (1 + scenario["c"] * eta) ** (-scenario["q"])
    return born, kept


def _panel(parameters, scenario, cells, seed):
    trials = parameters["potential_modes_per_cell"]
    rng = Random(seed)
    counts = []
    for cell in cells:
        birth, survival = _probabilities(parameters, scenario, cell)
        born = stable = observed = 0
        for _ in range(trials):
            birth_draw, survival_draw, detection_draw = rng.random(), rng.random(), rng.random()
            formed = birth_draw < birth
            retained = formed and survival_draw < survival
            born += formed
            stable += retained
            observed += retained and detection_draw < cell.detection
        counts.append(Counts(born, stable, observed))
    return counts


def _shape_grid(parameters):
    kappa, b, c, q = (sorted(parameters[f"model_{name}"]) for name in ("kappa", "b", "c", "q"))
    grids = {
        "LINEAR": [()],
        "SATURATION": product(kappa),
        "HUMP_EXP": product(kappa, b),
        "HUMP_RAT": product(kappa, c, q),
    }
    eligible, audit = {}, {}
    for family, grid in grids.items():
        shapes = [Shape(family, values) for values in grid]
        if family in _FAMILIES[2:]:
            selected = [shape for shape in shapes if all(map(shape.interior, parameters["diversities"]))]
        else:
            selected = shapes
        if not selected:
            raise ValueError(f"E12: для {family} нет допустимых форм на совместной сетке разнообразия")
        eligible[family] = selected
        audit[family] = {"candidates": len(shapes), "eligible": len(selected), "excluded": len(shapes) - len(selected)}
    return eligible, audit


def _brier(probability, share):
    return probability * probability - 2 * probability * share + share


def _coverage(cell, assumed_detection):
    return cell.detection if assumed_detection is None else assumed_detection


def _fit_grid(shapes, cells, responses, max_diversity, assumed_detection):
    fits = {}
    detection = [_coverage(cell, assumed_detection) for cell in cells]
    for family, grid in shapes.items():
        candidates = []
        for shape in grid:
            x = [
                shape.value(cell.eta, cell.diversity, max_diversity) * probability
                for cell, probability in zip(cells, detection, strict=True)
            ]
            denominator = fsum(value * value for value in x)
            if denominator <= 0:
                raise ValueError(f"E12: нулевая норма предиктора {family}")
            coefficient = min(1.0, max(0.0, fsum(value * share for value, share in zip(x, responses, strict=True)) / denominator))
            brier = fmean(
                _brier(coefficient * value, share) for value, share in zip(x, responses, strict=True)
            )
            candidates.append(Fit(shape, coefficient, brier))
        # Сетка уже отсортирована лексикографически, min оставляет первый из равных минимумов.
        fits[family] = min(candidates, key=lambda fit: fit.train_brier)
    return fits


def _peak_summary(shape, amplitude, parameters):
    maximum_d = max(parameters["diversities"])
    peaks = []
    for diversity in parameters["diversities"]:
        optimum = shape.maximizer(diversity)
        peak = amplitude * shape.value(optimum, diversity, maximum_d)
        at_zero = amplitude * shape.value(0.0, diversity, maximum_d)
        at_one = amplitude * shape.value(1.0, diversity, maximum_d)
        peaks.append({
            "diversity": diversity,
            "eta": optimum,
            "interior_shape": shape.interior(diversity),
            "interior_maximum": amplitude > 0 and shape.interior(diversity),
            "unique_maximum": amplitude > 0,
            "height": peak,
            "height_at_eta_0": at_zero,
            "height_at_eta_1": at_one,
            "height_above_best_endpoint": peak - max(at_zero, at_one),
        })
    return peaks


def _analytic_controls(parameters):
    # k/expm1(k) убывает при k>0. Для рационального порога множитель 1+1/c тоже убывает.
    k_min, k_max = 1.08, 2.52
    exp_min, exp_max = _exp_threshold(k_max), _exp_threshold(k_min)
    rat_min, rat_max = _rat_threshold(k_max, 2.6), _rat_threshold(k_min, 1.8)
    boundary = [
        {"k": k, "b": 0.45, "strict_threshold": _exp_threshold(k),
         "stationary_eta": log1p(k / 0.45) / k, "interior": 0.45 > _exp_threshold(k)}
        for k in (k_min, 1.8, k_max)
    ]
    discovered_k = [parameters["true_kappa"] * d for d in parameters["diversities"]]
    return {
        "monotone_profiles_strictly_increasing_for_positive_amplitude": True,
        "true_k_values_from_configuration": discovered_k,
        "exponential_region_from_card": {
            "k_range": [k_min, k_max], "b_range": [0.9, 1.2], "threshold_range": [exp_min, exp_max],
            "interior_throughout": 0.9 > exp_max,
        },
        "rational_region_from_card": {
            "k_range": [k_min, k_max], "c_range": [1.8, 2.6], "q_range": [1.4, 1.8],
            "threshold_range": [rat_min, rat_max], "interior_throughout": 1.4 > rat_max,
        },
        "boundary_b_0_45": boundary,
    }


def _observed_shares(panel, trials):
    return [cell.observed / trials for cell in panel]


def _predict(fit, cells, maximum_d, assumed_detection):
    return [
        fit.amplitude * fit.shape.value(cell.eta, cell.diversity, maximum_d) * _coverage(cell, assumed_detection)
        for cell in cells
    ]


def _fit_channel(config, shapes, train_cells, train, holdout_cells, holdout, assumed_detection=None):
    parameters = config["parameters"]
    trials = parameters["potential_modes_per_cell"]
    maximum_d = max(parameters["diversities"])
    cell_means = [fmean(count.observed for count in cell_counts) / trials for cell_counts in zip(*train, strict=True)]
    train_fits = _fit_grid(shapes, train_cells, cell_means, maximum_d, assumed_detection)
    selected = {
        label: min(families, key=lambda family: train_fits[family].train_brier)
        for label, families in (("MONOTONE", _FAMILIES[:2]), ("HUMP", _FAMILIES[2:]))
    }
    shares = [_observed_shares(panel, trials) for panel in holdout]
    models = {}
    for family, fit in train_fits.items():
        predictions = _predict(fit, holdout_cells, maximum_d, assumed_detection)
        scores = [
            fmean(_brier(p, y) for p, y in zip(predictions, panel, strict=True))
            for panel in shares
        ]
        models[family] = {
            "parameters": dict(zip(_PARAMETER_NAMES[family], fit.shape.parameters, strict=True)),
            "amplitude": fit.amplitude,
            "train_brier": fit.train_brier,
            "holdout_panel_brier": scores,
            "mean_holdout_brier": fmean(scores),
            "holdout_cell_predicted_observed_probability": predictions,
            "profile_peaks_without_detection": _peak_summary(fit.shape, fit.amplitude, parameters),
        }
    return {
        "coverage_mode": "known" if assumed_detection is None else "assumed_constant",
        "assumed_detection": assumed_detection,
        "models": models,
        "train_selected_families": selected,
    }


def _comparison(channel, bootstrap, level, margin):
    selected, models = channel["train_selected_families"], channel["models"]
    before, after = selected["MONOTONE"], selected["HUMP"]
    values = [
        left - right for left, right in zip(
            models[before]["holdout_panel_brier"], models[after]["holdout_panel_brier"], strict=True,
        )
    ]
    effect = mean_effect(values, bootstrap, level, exact=not any(values))
    lower, upper = effect["interval"]
    if lower > margin:
        status = "positive"
    elif upper <= margin:
        status = "at_or_below_margin"
    else:
        status = "inconclusive"
    return {
        "before": before, "after": after, "level": level, "margin": margin, "status": status,
        "holdout_panel_gains": values, **effect,
    }


def _cell_summary(cells, panels, trials):
    result = []
    for cell, counts in zip(cells, zip(*panels, strict=True), strict=True):
        result.append({
            "eta": cell.eta,
            "diversity": cell.diversity,
            "true_detection_probability": cell.detection,
            "mean_born_share": fmean(item.born for item in counts) / trials,
            "mean_stable_share": fmean(item.stable for item in counts) / trials,
            "mean_observed_share": fmean(item.observed for item in counts) / trials,
        })
    return result


def _validate(config, train_seeds, holdout_seeds):
    parameters = config["parameters"]
    diversities = parameters["diversities"]
    scenarios = parameters["scenarios"]
    trials = parameters["potential_modes_per_cell"]
    if (
        set(scenarios) != _NULLS | _ALTERNATIVES or type(trials) is not int or trials < 1
        or not diversities or len(set(diversities)) != len(diversities)
        or not all(isfinite(d) and d > 0 for d in diversities)
        or not 0 < parameters["usual_detection"] <= 1
        or not isfinite(parameters["preservation_slope"]) or parameters["preservation_slope"] < 0
        or not isfinite(parameters["true_kappa"]) or parameters["true_kappa"] <= 0
    ):
        raise ValueError("E12: некорректные параметры генератора")
    for item in scenarios.values():
        retention = item["retention"]
        if (
            item["formation"] not in {"linear", "saturation"}
            or retention not in {"fixed", "exponential", "rational"}
            or type(item["biased_observation"]) is not bool
        ):
            raise ValueError("E12: недопустимое описание сценария")
        terms = {"fixed": (), "exponential": ("b",), "rational": ("c", "q")}[retention]
        if not all(isfinite(item[key]) and item[key] > 0 for key in terms):
            raise ValueError("E12: недопустимый параметр сохранения")
    for name in ("kappa", "b", "c", "q"):
        values = parameters[f"model_{name}"]
        if not values or len(set(values)) != len(values) or not all(isfinite(value) and value > 0 for value in values):
            raise ValueError(f"E12: некорректная сетка {name}")

    train_eta, holdout_eta = config["split"]["train"]["eta"], config["split"]["holdout"]["eta"]
    if set(train_eta) & set(holdout_eta) != {0, 1} or any(
        len(eta) != len(set(eta)) or not all(0 <= value <= 1 for value in eta)
        for eta in (train_eta, holdout_eta)
    ):
        raise ValueError("E12: сетки eta могут иметь общими только концы 0 и 1")
    uncertainty = config["uncertainty"]
    margin = config["thresholds"]["brier_margin"]
    if (
        not train_seeds or not holdout_seeds or set(train_seeds) & set(holdout_seeds)
        or uncertainty["bootstrap_seed"] in set(train_seeds) | set(holdout_seeds)
        or uncertainty["primary_contrasts"] != 6 or not 0 < uncertainty["familywise_level"] < 1
        or uncertainty["replicates"] < 2 or not isfinite(margin) or margin <= 0
    ):
        raise ValueError("E12: некорректные параметры удержания, сравнений или интервалов")


def run(config, _registry):
    parameters = config["parameters"]
    train_seeds = list(fold_seeds(config["split"], "train"))
    holdout_seeds = list(fold_seeds(config["split"], "holdout"))
    _validate(config, train_seeds, holdout_seeds)
    shapes, shape_audit = _shape_grid(parameters)
    uncertainty = config["uncertainty"]
    margin = config["thresholds"]["brier_margin"]
    bootstrap = bootstrap_indices(len(holdout_seeds), uncertainty)
    results = {}
    for name, scenario in parameters["scenarios"].items():
        train_cells = _cells(parameters, scenario, config["split"]["train"]["eta"])
        holdout_cells = _cells(parameters, scenario, config["split"]["holdout"]["eta"])
        train = [_panel(parameters, scenario, train_cells, seed) for seed in train_seeds]
        holdout = [_panel(parameters, scenario, holdout_cells, seed) for seed in holdout_seeds]
        known = _fit_channel(config, shapes, train_cells, train, holdout_cells, holdout)
        primary = _comparison(known, bootstrap, adjusted_level(uncertainty), margin)
        expected = "at_or_below_margin" if name in _NULLS else "positive"
        primary.update(expected_status=expected, passed=primary["status"] == expected)
        true_shape, true_amplitude = _true_profile(parameters, scenario)
        trials = parameters["potential_modes_per_cell"]
        summary = {
            "primary": primary,
            "known_coverage": known,
            "true_stable_peaks": _peak_summary(true_shape, true_amplitude, parameters),
            "train_cells": _cell_summary(train_cells, train, trials),
            "holdout_cells": _cell_summary(holdout_cells, holdout, trials),
            "passed": primary["passed"],
        }
        if name == "preservation_bias":
            assumed = parameters["usual_detection"]
            diagnostic = _fit_channel(config, shapes, train_cells, train, holdout_cells, holdout, assumed)
            diagnostic["contrast"] = _comparison(diagnostic, bootstrap, uncertainty["familywise_level"], margin)
            apparent = Shape("HUMP_EXP", (parameters["true_kappa"], parameters["preservation_slope"]))
            summary["true_observed_peaks"] = _peak_summary(apparent, assumed, parameters)
            summary["diagnostic_assumed_constant_coverage"] = diagnostic
        results[name] = summary
    return {
        "scenarios": results,
        "train_seeds": train_seeds,
        "holdout_seeds": holdout_seeds,
        "shape_grid": shape_audit,
        "analytic_controls": _analytic_controls(parameters),
        "passed": all(result["passed"] for result in results.values()),
    }
