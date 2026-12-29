"""Свойства формул в допустимых областях параметров."""

from fractions import Fraction
import math

import pytest
from hypothesis import assume, given, strategies as st

from worldview import core


COUNTS = st.integers(min_value=0, max_value=10_000)
RATES = st.integers(min_value=0, max_value=100)
MASSES = st.lists(COUNTS, min_size=1, max_size=12)
YEARS = st.integers(min_value=-100_000, max_value=100_000)


@given(st.data(), MASSES)
def test_jsd_symmetry_bounds_and_category_permutation(data, left):
    right = data.draw(st.lists(COUNTS, min_size=len(left), max_size=len(left)))
    assume(sum(left) > 0 and sum(right) > 0)
    order = data.draw(st.permutations(range(len(left))))
    divergence = core.js_divergence(left, right)
    assert 0 <= divergence <= 1
    assert divergence == core.js_divergence(right, left)
    assert divergence == core.js_divergence([left[i] for i in order], [right[i] for i in order])
    assert core.js_divergence(left, left) == 0


@given(st.data(), MASSES, st.integers(min_value=1, max_value=100))
def test_heterogeneity_preserves_category_renaming_and_scale(data, masses, factor):
    assume(sum(masses) > 0)
    order = data.draw(st.permutations(range(len(masses))))
    result = core.heterogeneity(masses)
    assert 0 <= result <= 1
    assert result == pytest.approx(core.heterogeneity([factor * masses[i] for i in order]), abs=1e-15)


@given(MASSES)
def test_heterogeneity_without_replacement_matches_unordered_pairs(counts):
    total = sum(counts)
    assume(total >= 2)
    same = sum(math.comb(count, 2) for count in counts)
    pairs = math.comb(total, 2)
    assert core.heterogeneity_without_replacement(counts) == (pairs - same) / pairs


@given(st.data())
def test_region_additivity_and_person_renaming(data):
    members = tuple(range(data.draw(st.integers(min_value=2, max_value=10))))
    split = data.draw(st.integers(min_value=1, max_value=len(members) - 1))
    r, s = frozenset(members[:split]), frozenset(members[split:])
    participants = st.frozensets(st.sampled_from(members), min_size=1)
    definitions = data.draw(st.lists(st.tuples(participants, RATES, RATES), max_size=12))
    events = [core.Event(*definition) for definition in definitions]
    total = core.participation_flow(events, r | s)
    flow_r = core.participation_flow(events, r)
    flow_s = core.participation_flow(events, s)
    assert total == flow_r + flow_s
    v_r, v_s = core.participation_clock_rate(len(r), flow_r), core.participation_clock_rate(len(s), flow_s)
    combined = core.participation_clock_rate(len(members), total)
    assert combined == pytest.approx((len(r) * v_r + len(s) * v_s) / len(members), abs=1e-15)

    renamed = dict(enumerate(data.draw(st.permutations([f"person-{i}" for i in members]))))
    renamed_events = [
        core.Event(frozenset(renamed[person] for person in event.participants), event.frequency, event.weight)
        for event in events
    ]
    assert total == core.participation_flow(renamed_events)
    assert flow_r == core.participation_flow(renamed_events, {renamed[person] for person in r})


@given(COUNTS, COUNTS, RATES, RATES, st.integers(min_value=1, max_value=100))
def test_pair_and_homogeneous_clock_monotonicity(n0, n1, q0, q1, kstar):
    n0, n1 = sorted((n0, n1))
    q0, q1 = sorted((q0, q1))
    j0, j1 = core.pair_intensity(n0, q0), core.pair_intensity(n1, q1)
    assert j0 <= j1
    assert core.order_clock_rate(n1, 2, q1, kstar) == core.clock_rate(n1, j1, kstar)
    if n0 > 0:
        assert core.clock_rate(n0, j0, kstar) <= core.clock_rate(n1, j1, kstar)
        assert core.clock_rate(n1, j1, kstar + 1) <= core.clock_rate(n1, j1, kstar)


@given(COUNTS, COUNTS, st.integers(min_value=1, max_value=12), RATES)
def test_higher_order_monotonicity_in_population_at_fixed_order(n0, n1, order, q):
    n0, n1 = sorted((n0 + 1, n1 + 1))
    assert core.combinations(n0, order) <= core.combinations(n1, order)
    assert core.order_clock_rate(n0, order, q) <= core.order_clock_rate(n1, order, q)


@given(st.integers(min_value=2, max_value=100), RATES, RATES,
       st.integers(min_value=1, max_value=100))
def test_group_monotonicity_in_linkage(n, eta0, eta1, q):
    eta0, eta1 = sorted((eta0 / 100, eta1 / 100))
    before = core.two_societies(n, eta0, q)
    after = core.two_societies(n, eta1, q)
    assert before.local_j == after.local_j
    assert before.total_j <= after.total_j
    assert before.combined_rate <= after.combined_rate
    assert before.rate_ratio <= after.rate_ratio
    assert before.epoch_duration_ratio >= after.epoch_duration_ratio


@given(MASSES, RATES, RATES)
def test_multiplier_monotonicity_in_weight(values, gamma0, gamma1):
    assume(sum(values) > 0)
    gamma0, gamma1 = sorted((gamma0, gamma1))
    assert core.heterogeneity_multiplier(values, 1) == 1
    assert core.heterogeneity_multiplier(values, gamma0) <= core.heterogeneity_multiplier(values, gamma1)


@given(YEARS, YEARS)
def test_calendar_is_bijective_and_preserves_order(t0, t1):
    y0 = core.astronomical_to_historical(t0)
    y1 = core.astronomical_to_historical(t1)
    assert y0 != 0 and y1 != 0
    assert core.historical_to_astronomical(y0) == t0
    assert core.historical_to_astronomical(y1) == t1
    assert (t0 < t1) == (y0 < y1)


@given(st.integers(min_value=1, max_value=20), st.integers(min_value=1, max_value=10),
       st.lists(RATES, min_size=3, max_size=3), st.integers(min_value=1, max_value=100))
def test_trapezoid_additivity_and_time_rescaling(n, step, flow, kstar):
    seasons = [-step, 0, step]
    samples = [core.ClockSample(100 * t, n, j) for t, j in zip(seasons, flow, strict=True)]
    rescaled = [core.ClockSample(t, n, 100 * j) for t, j in zip(seasons, flow, strict=True)]
    whole = core.integrate_clock(samples, kstar)
    first = core.integrate_clock(samples[:2], kstar)
    second = core.integrate_clock(samples[1:], kstar)
    altered = core.integrate_clock(rescaled, 100 * kstar)
    expected = Fraction(100 * step * (flow[0] + 2 * flow[1] + flow[2]), n * kstar)
    assert whole.theta == float(expected)
    assert whole.theta == pytest.approx(first.theta + second.theta, rel=1e-15)
    assert whole.population_time == first.population_time + second.population_time
    assert whole.theta == pytest.approx(100 * altered.theta, rel=1e-15)
    assert whole.population_time == 100 * altered.population_time
