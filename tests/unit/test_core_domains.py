"""Границы определения, неизвестные величины и численная устойчивость."""

import math

import pytest

from worldview import core


@pytest.mark.parametrize(("function", "args"), [
    (core.combinations, (-1, 2)),
    (core.pair_intensity, (1.5, 1)),
    (core.pair_intensity, (True, 1)),
    (core.pair_intensity, (0, -1)),
    (core.pair_intensity, (10, math.nan)),
    (core.clock_rate, (0, -1)),
    (core.clock_rate, (1, 0, 0)),
    (core.clock_rate, (1, math.inf)),
    (core.clock_rate, (math.inf, 1)),
    (core.order_clock_rate, (5, 0)),
    (core.two_societies, (5, 1.1)),
    (core.heterogeneity, ([],)),
    (core.heterogeneity, ([0, 0],)),
    (core.heterogeneity, ([1, math.inf],)),
    (core.heterogeneity_without_replacement, ([1.5, 2],)),
    (core.heterogeneity_multiplier, ([1, 2], -0.5)),
    (core.js_divergence, ([None], [1, 2])),
    (core.js_divergence, (None, [-1, 1])),
    (core.historical_to_astronomical, (0,)),
    (core.astronomical_to_historical, (0.5,)),
    (core.kapitza_population, (100, 1000, 100)),
    (core.kapitza_lives, (0, -10, 1000, 100, 20)),
    (core.kapitza_lives, (0, 10, 1000, 100, 0)),
])
def test_domain_violation(function, args):
    with pytest.raises(ValueError):
        function(*args)


def test_unknown_values_and_zeros():
    assert core.clock_rate(None, 0) is None
    assert core.clock_rate(0, 0) is None
    assert core.clock_rate(10.5, 0) == 0
    assert core.clock_rate(10.5, None) is None
    assert core.clock_rate(10.5, 0, None) is None
    assert core.pair_intensity(1, None) == 0
    assert core.pair_intensity(None, 0) == 0
    assert core.order_clock_rate(3, 5, None) == 0
    assert core.order_clock_rate(0, 3) is None
    assert core.heterogeneity([1, None]) is None
    assert core.heterogeneity_without_replacement([0, 1]) is None
    assert core.js_distance([1, None], [0, 1]) is None
    assert core.astronomical_to_historical(None) is None
    assert core.kapitza_population(None, 1000, 100) is None


def test_zero_reference_for_ratios():
    isolated = core.two_societies(10, 0.5, 0)
    assert isolated.total_j == 0
    assert isolated.combined_rate == 0
    assert isolated.rate_ratio is None
    assert isolated.epoch_duration_ratio is None
    singleton = core.two_societies(1, 1)
    assert singleton.local_rate == 0 and singleton.combined_rate == 1
    assert singleton.rate_ratio is None
    assert core.doubling_effect(2, 3).exact is None


def test_exact_large_and_empty_counts():
    assert core.combinations(0, 0) == 1
    assert core.combinations(0, 1) == 0
    assert core.combinations(1_000_000_000, 2) == 499_999_999_500_000_000
    assert core.order_clock_rate(1, 1) == 1


def test_event_weights_and_repetitions():
    event = core.Event(frozenset({"a", "b", "c"}), frequency=2.5, weight=0.8)
    twice = [event, event]
    assert core.participation_flow(twice) == pytest.approx(12)
    assert core.participation_flow(twice, {"a", "b"}) == pytest.approx(8)
    assert core.participation_clock_rate(3, core.participation_flow(twice), 2) == pytest.approx(2)
    assert core.participation_flow([core.Event(frozenset({"a"}), None)], {"b"}) == 0
    assert core.participation_flow([core.Event(frozenset({"a"}), None)], {"a"}) is None
    assert core.participation_flow(None) is None
    with pytest.raises(ValueError):
        core.Event(("a", "a"))
    with pytest.raises(ValueError):
        core.Event(frozenset())


def test_clock_unknown_interval_does_not_impute():
    samples = [
        core.ClockSample(-1, 2, 1),
        core.ClockSample(0, 2, None),
        core.ClockSample(1, 2, 1),
        core.ClockSample(2, 2, 1),
    ]
    result = core.integrate_clock(samples)
    assert result.population_time == 6 and result.theta is None
    assert [interval.increment for interval in result.intervals] == [None, None, 1]
    assert [interval.cumulative for interval in result.intervals] == [None, None, None]


@pytest.mark.parametrize("samples", [
    [core.ClockSample(0, 2, 1)],
    [core.ClockSample(0, 2, 1), core.ClockSample(0, 2, 1)],
    [core.ClockSample(1, 2, 1), core.ClockSample(0, 2, 1)],
    [core.ClockSample(0, 2, 1), core.ClockSample(None, 2, 1)],
])
def test_integration_requires_distinct_increasing_known_times(samples):
    with pytest.raises(ValueError):
        core.integrate_clock(samples)


def test_intermediate_values_need_not_fit_float():
    assert math.isclose(core.clock_rate(1e308, 1e308, 1e308), 2e-308)
    assert math.isclose(core.pair_intensity(10**170, 1e-100), 5e239)
    integral = core.integrate_clock([core.ClockSample(0, 1e308, 0), core.ClockSample(1, 1e308, 0)])
    assert integral.population_time == 1e308 and integral.theta == 0
    assert math.isclose(core.kapitza_population_time(0, 1e-300, 1e300, 1e300), 1e-300)
    # Отсчёты v сами округляются до нуля, их интеграл ещё представим.
    integral = core.integrate_clock([core.ClockSample(0, 1, 1e-300), core.ClockSample(1e100, 1, 1e-300)], 1e100)
    assert integral.initial_rate == 0
    assert math.isclose(integral.theta, 2e-300)
    with pytest.raises(ValueError, match="конечное число"):
        core.pair_intensity(10**170)


def test_heterogeneity_and_jsd_with_very_different_masses():
    assert core.normalize([1e308, 1e308]) == (0.5, 0.5)
    assert core.normalize([10**600, 1.0]) == (1, 0)
    assert math.isclose(core.heterogeneity([1, 1e-200]), 2e-200)
    assert math.isclose(core.js_divergence([1, 1e-200], [1, 0]), 5e-201)
    assert core.js_divergence([10**12, 10**12], [10**12 + 1, 10**12 - 1]) > 0
