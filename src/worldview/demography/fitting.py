"""Weighted calibration of the three growth curves in E02 v1.0.0."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import exp, fsum, isfinite, log, log1p, sqrt


_MIN_OFFSET = 1.0
_MAX_OFFSET = 100_000.0
_MIN_POWER = 0.05
_MAX_POWER = 4.0
_GRID_INTERVALS = 512


@dataclass(frozen=True)
class ModelFit:
    parameters: dict[str, float]
    train_log_rmse: float
    boundary: tuple[str, ...]
    profile: dict[str, float] = field(default_factory=dict)

    def log_population(self, year: float) -> float | None:
        """Return the log prediction within the model's temporal domain."""
        parameters = self.parameters
        if "rate" in parameters:
            return log(parameters["population_at_reference"]) + parameters["rate"] * (
                year - parameters["reference_year"]
            )
        pole = parameters["tc"]
        if year >= pole:
            return None
        if "a" in parameters:
            return log(parameters["a"]) - log(pole - year)
        reference = parameters["reference_year"]
        reference_gap = pole - reference
        if year <= reference:
            log_ratio = log1p((reference - year) / reference_gap)
        else:
            log_ratio = log(pole - year) - log(reference_gap)
        return log(parameters["population_at_reference"]) - parameters["p"] * log_ratio


@dataclass(frozen=True)
class _WeightedFit:
    mse: float
    intercept: float
    slope: float


def _fit_line(
    predictor: Sequence[float],
    observed: Sequence[float],
    weights: Sequence[float],
    observed_mean: float,
    min_slope: float,
    max_slope: float,
) -> _WeightedFit:
    predictor_mean = fsum(w * x for w, x in zip(weights, predictor))
    centered = [x - predictor_mean for x in predictor]
    covariance = fsum(
        w * x * (y - observed_mean) for w, x, y in zip(weights, centered, observed)
    )
    variance = fsum(w * x * x for w, x in zip(weights, centered))
    slope = min(max(covariance / variance, min_slope), max_slope)
    intercept = observed_mean - slope * predictor_mean
    mse = fsum(
        w * ((y - observed_mean) - slope * x) ** 2
        for w, x, y in zip(weights, centered, observed)
    )
    return _WeightedFit(mse, intercept, slope)


def _refine_minimum(
    evaluate: Callable[[float], _WeightedFit], low: float, high: float
) -> tuple[float, _WeightedFit]:
    """Refine a bracket in log offset with a golden-section search."""
    fraction = (sqrt(5.0) - 1.0) / 2.0
    left = high - fraction * (high - low)
    right = low + fraction * (high - low)
    left_fit, right_fit = evaluate(left), evaluate(right)
    while high - low > 1e-11:
        if left_fit.mse <= right_fit.mse:
            high, right, right_fit = right, left, left_fit
            left = high - fraction * (high - low)
            left_fit = evaluate(left)
        else:
            low, left, left_fit = left, right, right_fit
            right = low + fraction * (high - low)
            right_fit = evaluate(right)
    return min((left, left_fit), (right, right_fit), key=lambda point: point[1].mse)


def _fit_pole(
    reference: float,
    elapsed: Sequence[float],
    observed: Sequence[float],
    weights: Sequence[float],
    observed_mean: float,
    free_power: bool,
) -> ModelFit:
    max_log_offset = log(_MAX_OFFSET)

    def offset(log_offset: float) -> float:
        if log_offset == max_log_offset:
            return _MAX_OFFSET
        return exp(log_offset)

    def evaluate(log_offset: float) -> _WeightedFit:
        distance = offset(log_offset)
        predictor = [-log1p(-delta / distance) for delta in elapsed]
        return _fit_line(
            predictor,
            observed,
            weights,
            observed_mean,
            _MIN_POWER if free_power else 1.0,
            _MAX_POWER if free_power else 1.0,
        )

    grid = [max_log_offset * (index / _GRID_INTERVALS) for index in range(_GRID_INTERVALS + 1)]
    grid_fits = [evaluate(point) for point in grid]
    candidates = list(zip(grid, grid_fits))
    # Refine the endpoint neighborhoods too, where the minimum may fall between
    # the endpoint and the first interior grid point.
    candidates.append(_refine_minimum(evaluate, grid[0], grid[1]))
    candidates.append(_refine_minimum(evaluate, grid[-2], grid[-1]))
    for index in range(1, _GRID_INTERVALS):
        previous = grid_fits[index - 1].mse
        current = grid_fits[index].mse
        following = grid_fits[index + 1].mse
        if current <= min(previous, following) and current < max(previous, following):
            candidates.append(_refine_minimum(evaluate, grid[index - 1], grid[index + 1]))

    log_offset, fitted = min(candidates, key=lambda point: (point[1].mse, point[0]))
    distance = offset(log_offset)
    boundary = []
    if distance == _MIN_OFFSET:
        boundary.append("pole_offset_min")
    if distance == _MAX_OFFSET:
        boundary.append("pole_offset_max")
    parameters = {"tc": reference + distance}
    if free_power:
        parameters.update(
            reference_year=reference,
            population_at_reference=exp(fitted.intercept),
            p=fitted.slope,
        )
        if fitted.slope == _MIN_POWER:
            boundary.append("p_min")
        if fitted.slope == _MAX_POWER:
            boundary.append("p_max")
    else:
        parameters["a"] = exp(fitted.intercept + log(distance))
    profile = {
        "min_pole_offset": _MIN_OFFSET,
        "max_pole_offset": _MAX_OFFSET,
        "rmse_at_min_pole_offset": sqrt(grid_fits[0].mse),
        "rmse_at_max_pole_offset": sqrt(grid_fits[-1].mse),
        "max_grid_rmse": sqrt(max(fitted.mse for fitted in grid_fits)),
    }
    return ModelFit(parameters, sqrt(fitted.mse), tuple(boundary), profile)


def fit_models(
    years: Sequence[float],
    populations: Sequence[float],
    weights: Sequence[float] | None = None,
) -> dict[str, ModelFit]:
    """Calibrate E02 curves on at least eight distinct years."""
    if len(years) != len(populations) or (weights is not None and len(years) != len(weights)):
        raise ValueError("years, populations and weights must have equal lengths")
    if not all(isfinite(year) for year in years) or len(set(years)) != len(years):
        raise ValueError("calibration years must be finite and distinct")
    if len(years) < 8:
        raise ValueError("at least eight calibration years are required")
    if not all(isfinite(population) and population > 0.0 for population in populations):
        raise ValueError("calibration populations must be finite and positive")

    if weights is None:
        normalized = [1.0 / len(years)] * len(years)
    else:
        if not all(isfinite(weight) and weight > 0.0 for weight in weights):
            raise ValueError("calibration weights must be finite and positive")
        scale = max(weights)
        scaled = [weight / scale for weight in weights]
        total = fsum(scaled)
        normalized = [weight / total for weight in scaled]

    reference = float(max(years))
    elapsed = [year - reference for year in years]
    observed = [log(population) for population in populations]
    observed_mean = fsum(w * y for w, y in zip(normalized, observed))
    linear = _fit_line(elapsed, observed, normalized, observed_mean, 0.0, float("inf"))
    exponential = ModelFit(
        {
            "reference_year": reference,
            "population_at_reference": exp(linear.intercept),
            "rate": linear.slope,
        },
        sqrt(linear.mse),
        ("rate_min",) if linear.slope == 0.0 else (),
    )
    return {
        "exponential": exponential,
        "hyperbolic": _fit_pole(reference, elapsed, observed, normalized, observed_mean, False),
        "power": _fit_pole(reference, elapsed, observed, normalized, observed_mean, True),
    }
