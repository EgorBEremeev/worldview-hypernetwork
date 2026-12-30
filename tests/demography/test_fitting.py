import math

import pytest

from worldview.demography.fitting import fit_models


YEARS = [1, 200, 400, 800, 1000, 1500, 1800, 1850]


def test_exponential_recovers_rate_and_population():
    populations = [600e6 * math.exp(0.0015 * (year - 1850)) for year in YEARS]

    exponential = fit_models(YEARS, populations)["exponential"]

    assert exponential.parameters == pytest.approx(
        {"reference_year": 1850, "population_at_reference": 600e6, "rate": 0.0015}
    )
    assert exponential.train_log_rmse < 1e-12
    assert exponential.log_population(1900) == pytest.approx(math.log(600e6) + 0.075)
    assert exponential.boundary == ()
    assert exponential.profile == {}


def test_hyperbola_recovers_amplitude_and_pole():
    pole, amplitude = 2007, 186e9
    populations = [amplitude / (pole - year) for year in YEARS]

    fit = fit_models(YEARS, populations)["hyperbolic"]

    assert fit.parameters == pytest.approx({"a": amplitude, "tc": pole}, rel=1e-9)
    assert fit.train_log_rmse < 1e-10
    assert fit.log_population(1900) == pytest.approx(math.log(amplitude / (pole - 1900)))
    fitted_pole = fit.parameters["tc"]
    assert fit.log_population(fitted_pole) is None
    assert fit.log_population(fitted_pole + 1) is None
    assert fit.boundary == ()
    assert fit.profile["rmse_at_min_pole_offset"] > fit.train_log_rmse
    assert fit.profile["rmse_at_max_pole_offset"] > fit.train_log_rmse


def test_free_power_recovers_power_and_pole_with_weights():
    pole, power = 1985, 1.65
    reference_population = 600e6
    populations = [
        reference_population * ((pole - YEARS[-1]) / (pole - year)) ** power for year in YEARS
    ]

    fit = fit_models(YEARS, populations, [7, 6, 5, 4, 3, 2, 1, 1])["power"]

    assert fit.parameters == pytest.approx(
        {"reference_year": 1850, "population_at_reference": reference_population, "tc": pole, "p": power},
        rel=1e-9,
    )
    assert fit.train_log_rmse < 1e-10
    assert fit.log_population(1900) == pytest.approx(
        math.log(reference_population * ((pole - 1850) / (pole - 1900)) ** power)
    )
    assert fit.log_population(fit.parameters["tc"]) is None
    assert fit.boundary == ()


def test_weighted_decrease_fits_constant_exponential():
    observed = [16, 15, 14, 13, 12, 11, 10, 9]
    populations = [math.exp(log_population) for log_population in observed]
    weights = [1, 1, 1, 1, 1, 1, 1, 9]
    fit = fit_models(YEARS, populations, weights)["exponential"]
    mean = sum(weight * value for weight, value in zip(weights, observed)) / sum(weights)
    rmse = math.sqrt(
        sum(weight * (value - mean) ** 2 for weight, value in zip(weights, observed)) / sum(weights)
    )

    assert fit.log_population(1900) == pytest.approx(mean)
    assert fit.train_log_rmse == pytest.approx(rmse)
    assert fit.parameters["rate"] == 0
    assert fit.boundary == ("rate_min",)


@pytest.mark.parametrize(
    ("pole_offset", "boundary", "fitted_offset"),
    [(0.5, "pole_offset_min", 1.0), (200_000.0, "pole_offset_max", 100_000.0)],
)
def test_hyperbolic_offset_limits(pole_offset, boundary, fitted_offset):
    populations = [1e11 / (YEARS[-1] + pole_offset - year) for year in YEARS]

    fit = fit_models(YEARS, populations)["hyperbolic"]

    assert fit.parameters["tc"] == YEARS[-1] + fitted_offset
    assert fit.boundary == (boundary,)


def test_flat_series_selects_minimum_power_and_farthest_pole():
    fits = fit_models(YEARS, [300e6] * len(YEARS))

    assert fits["exponential"].train_log_rmse == pytest.approx(0.0, abs=1e-14)
    assert fits["exponential"].boundary == ("rate_min",)
    power = fits["power"]
    assert power.parameters["p"] == 0.05
    assert power.parameters["tc"] == YEARS[-1] + 100_000
    assert power.boundary == ("pole_offset_max", "p_min")


def test_steep_series_selects_maximum_power():
    populations = [1e25 / (YEARS[-1] + 1 - year) ** 6 for year in YEARS]

    fit = fit_models(YEARS, populations)["power"]

    assert fit.parameters["p"] == 4
    assert fit.boundary == ("pole_offset_min", "p_max")


@pytest.mark.parametrize(
    ("years", "populations", "weights"),
    [
        (YEARS, [1] * 7, None),
        (YEARS[:7], [1] * 7, None),
        (YEARS[:-1] + [YEARS[0]], [1] * 8, None),
        (YEARS, [1] * 7 + [math.nan], None),
        (YEARS, [1] * 8, [1] * 7 + [0]),
    ],
)
def test_invalid_calibration_rejected(years, populations, weights):
    with pytest.raises(ValueError):
        fit_models(years, populations, weights)
