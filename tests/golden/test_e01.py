"""Математические эталоны E01 и паритет с исходным JavaScript."""

import json
from dataclasses import asdict
from pathlib import Path
import shutil
import subprocess

import pytest

from worldview import core


GOLDEN_DIR = Path(__file__).parent
ROOT = GOLDEN_DIR.parents[1]
FIXTURES = json.loads((GOLDEN_DIR / "e01.json").read_text(encoding="utf-8"))


def test_pair_and_clock():
    point = FIXTURES["pair"]
    assert core.pair_intensity(point["n"], point["q"]) == point["j"]
    assert core.clock_rate(point["n"], point["j"], point["kstar"]) == point["v"]


@pytest.mark.parametrize("point", FIXTURES["societies"], ids=["isolated", "partial", "full"])
def test_two_societies(point):
    inputs = ("n", "eta", "q", "kstar")
    result = core.two_societies(*(point[key] for key in inputs))
    assert asdict(result) == pytest.approx({key: value for key, value in point.items() if key not in inputs})
    if point["eta"] == 1:
        assert result.total_j == core.pair_intensity(2 * point["n"], point["q"])


@pytest.mark.parametrize("point", FIXTURES["heterogeneity"])
def test_heterogeneity(point):
    assert core.heterogeneity(point["masses"]) == point["h"]
    assert core.heterogeneity_multiplier(point["masses"], point["gamma"]) == point["multiplier"]


def test_heterogeneity_without_replacement():
    point = FIXTURES["finite_population_heterogeneity"]
    assert core.heterogeneity_without_replacement(point["counts"]) == point["h"]


def test_third_order():
    point = FIXTURES["higher_order"]
    assert core.combinations(point["n"], point["k"]) == point["combinations"]
    assert core.order_clock_rate(point["n"], point["k"]) == point["rate"]
    result = core.doubling_effect(point["n"], point["k"])
    assert result.exact == point["doubling"]
    assert result.asymptotic == point["asymptotic"]


def test_boundary():
    point = FIXTURES["boundary"]
    events = [core.Event(frozenset(point["participants"]))]
    r, s = frozenset(point["r"]), frozenset(point["s"])
    assert core.participation_flow(events, r) == point["participations_r"]
    assert core.participation_flow(events, s) == point["participations_s"]
    assert core.participation_flow(events, r | s) == point["participations_union"]


@pytest.mark.parametrize("point", FIXTURES["jsd"] + [FIXTURES["unknown_w"]])
def test_jsd(point):
    actual = core.js_divergence(point["left"], point["right"])
    if point["distance_squared"] is None:
        assert actual is None
        assert core.js_distance(point["left"], point["right"]) is None
    else:
        assert actual == pytest.approx(point["distance_squared"], abs=1e-15)
        assert core.js_distance(point["left"], point["right"]) == pytest.approx(actual**0.5)


@pytest.mark.parametrize("point", FIXTURES["zero_and_unknown"])
def test_zero_and_unknown(point):
    assert core.pair_intensity(point["n"], point["q"]) == point["j"]
    assert core.clock_rate(point["n"], point["j"]) == point["v"]


def test_calendar():
    assert [core.historical_to_astronomical(y) for y in FIXTURES["calendar"]["historical_years"]] == (
        FIXTURES["calendar"]["astronomical_years"]
    )
    assert [core.astronomical_to_historical(y) for y in FIXTURES["calendar"]["astronomical_years"]] == (
        FIXTURES["calendar"]["historical_years"]
    )


def test_change_of_unit():
    results = {}
    for unit, point in FIXTURES["units"].items():
        result = core.integrate_clock([core.ClockSample(*row) for row in point["samples"]], point["kstar"])
        assert result.theta == point["theta"]
        assert result.population_time == point["population_time"]
        results[unit] = result
    assert results["years"].theta == 100 * results["centuries"].theta
    assert results["years"].population_time == 100 * results["centuries"].population_time
    assert results["years"].initial_rate == results["centuries"].initial_rate
    assert results["years"].final_rate == results["centuries"].final_rate


def test_kapitza():
    point = FIXTURES["kapitza"]
    t1, t2, a, tc, lifetime = (point[key] for key in ("t1", "t2", "a", "tc", "lifetime"))
    assert core.kapitza_population(t1, a, tc) == point["population_1"]
    assert core.kapitza_population(t2, a, tc) == point["population_2"]
    assert core.kapitza_population_time(t1, t2, a, tc) == pytest.approx(point["population_time"])
    assert core.kapitza_lives(t1, t2, a, tc, lifetime) == pytest.approx(point["lives"])


def test_js_parity():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js необходим для сверки с исходным демонстратором")
    process = subprocess.run(
        [node, str(GOLDEN_DIR / "e01-reference.cjs")],
        cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8",
    )
    reference = json.loads(process.stdout)
    point = FIXTURES["pair"]
    assert reference["pair"] == [
        core.pair_intensity(point["n"], point["q"]),
        core.clock_rate(point["n"], point["j"], point["kstar"]),
    ]
    for point, expected in zip(FIXTURES["societies"], reference["societies"], strict=True):
        result = core.two_societies(*(point[key] for key in ("n", "eta", "q", "kstar")))
        assert list(asdict(result).values()) == pytest.approx(expected)
    for point, expected in zip(FIXTURES["heterogeneity"], reference["heterogeneity"], strict=True):
        assert [core.heterogeneity(point["masses"]),
                core.heterogeneity_multiplier(point["masses"], point["gamma"])] == pytest.approx(expected)
    point = FIXTURES["higher_order"]
    doubling = core.doubling_effect(point["n"], point["k"])
    assert core.combinations(point["n"], point["k"]) == int(reference["higher_order"][0])
    assert [core.order_clock_rate(point["n"], point["k"]), doubling.exact, doubling.asymptotic] == pytest.approx(
        reference["higher_order"][1:]
    )
    assert [core.js_divergence(point["left"], point["right"]) for point in FIXTURES["jsd"]] == pytest.approx(
        reference["jsd"], abs=1e-15
    )
    for point, expected in zip(FIXTURES["zero_and_unknown"][:2], reference["zeros"], strict=True):
        assert [core.pair_intensity(point["n"], point["q"]), core.clock_rate(point["n"], point["j"])] == expected
    for unit, point in FIXTURES["units"].items():
        result = core.integrate_clock([core.ClockSample(*row) for row in point["samples"]], point["kstar"])
        assert [result.theta, result.population_time, result.initial_rate, result.final_rate] == pytest.approx(
            reference["units"][unit]
        )
        expected_intervals = reference["intervals"][unit]
        assert len(result.intervals) == len(expected_intervals)
        for actual, expected in zip(result.intervals, expected_intervals, strict=True):
            assert [actual.start, actual.end, actual.increment, actual.cumulative] == pytest.approx(expected)
    point = FIXTURES["kapitza"]
    t1, t2, a, tc, lifetime = (point[key] for key in ("t1", "t2", "a", "tc", "lifetime"))
    assert [core.kapitza_population(t1, a, tc), core.kapitza_population(t2, a, tc),
            core.kapitza_lives(t1, t2, a, tc, lifetime)] == pytest.approx(reference["kapitza"])
