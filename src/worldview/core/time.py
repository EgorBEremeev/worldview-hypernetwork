"""Астрономическая шкала, интеграл сетевых часов и гиперболическая экспозиция."""

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from math import log, log1p
from sys import float_info

from ._numeric import MaybeNumber, Number, finite_result, integer, number
from .interactions import _rate_fraction


def historical_to_astronomical(year: int | None) -> int | None:
    """Год до н. э. задаётся отрицательным числом, год н. э. положительным."""
    year = integer(year, "исторический год")
    if year is None:
        return None
    if year == 0:
        raise ValueError("в историческом календаре нет нулевого года")
    return year + 1 if year < 0 else year


def astronomical_to_historical(year: int | None) -> int | None:
    """Обратное преобразование: 0 соответствует 1 году до н. э."""
    year = integer(year, "астрономический год")
    if year is None:
        return None
    return year - 1 if year <= 0 else year


@dataclass(frozen=True, slots=True)
class ClockSample:
    t: Number
    n: MaybeNumber
    j: MaybeNumber


@dataclass(frozen=True, slots=True)
class ClockInterval:
    start: Number
    end: Number
    increment: float | None
    cumulative: float | None


@dataclass(frozen=True, slots=True)
class ClockIntegral:
    theta: float | None
    population_time: float | None
    intervals: tuple[ClockInterval, ...]
    initial_rate: float | None
    final_rate: float | None


def _sample_rate(sample: ClockSample, kstar: MaybeNumber) -> Fraction | None:
    if not isinstance(sample, ClockSample):
        raise ValueError("ожидается отсчёт ClockSample")
    if number(sample.t, "t") is None:
        raise ValueError("t: для интегрирования требуется известное время")
    n = number(sample.n, "N", minimum=0)
    j = number(sample.j, "J", minimum=0)
    participation = None if j is None else 2 * Fraction(j)
    return _rate_fraction(n, participation, kstar)


def _optional_result(value: Fraction | None, name: str) -> float | None:
    return None if value is None else finite_result(value, name)


def integrate_clock(samples: Iterable[ClockSample], kstar: MaybeNumber = 1) -> ClockIntegral:
    """Интегралы по линейным интерполяциям v и N на известных интервалах."""
    kstar = number(kstar, "Kstar", positive=True)
    data = tuple(samples)
    if len(data) < 2:
        raise ValueError("для интегрирования нужны минимум два отсчёта")
    rates = tuple(_sample_rate(sample, kstar) for sample in data)
    intervals = []
    theta = Fraction(0)
    population_time = Fraction(0)
    for index in range(1, len(data)):
        before, after = data[index - 1], data[index]
        width = Fraction(after.t) - Fraction(before.t)
        if width <= 0:
            raise ValueError("время отсчётов должно строго возрастать")
        left, right = rates[index - 1], rates[index]
        increment = None if left is None or right is None else width * (left + right) / 2
        theta = None if theta is None or increment is None else theta + increment
        if before.n is None or after.n is None:
            population_time = None
        elif population_time is not None:
            population_time += width * (Fraction(before.n) + Fraction(after.n)) / 2
        intervals.append(ClockInterval(
            before.t, after.t, _optional_result(increment, "ΔTheta"), _optional_result(theta, "Theta"),
        ))
    return ClockIntegral(
        _optional_result(theta, "Theta"),
        _optional_result(population_time, "человеко-время"),
        tuple(intervals),
        _optional_result(rates[0], "начальная скорость"),
        _optional_result(rates[-1], "конечная скорость"),
    )


def _time_gap(t: MaybeNumber, tc: MaybeNumber) -> Fraction | None:
    t = number(t, "t")
    tc = number(tc, "Tc")
    if t is None or tc is None:
        return None
    if t >= tc:
        raise ValueError("гиперболическая формула применима только при t < Tc")
    return Fraction(tc) - Fraction(t)


def kapitza_population(t: MaybeNumber, a: MaybeNumber, tc: MaybeNumber) -> float | None:
    """Численность A/(Tc−t) внутри гиперболической фазы."""
    a = number(a, "A", positive=True)
    gap = _time_gap(t, tc)
    if a is None or gap is None:
        return None
    return finite_result(Fraction(a) / gap, "N(t)")


def _kapitza_exposure(t1, t2, a, tc) -> Fraction | None:
    a = number(a, "A", positive=True)
    gap1 = _time_gap(t1, tc)
    gap2 = _time_gap(t2, tc)
    if t1 is not None and t2 is not None and t2 <= t1:
        raise ValueError("t2 должно быть больше t1")
    if a is None or gap1 is None or gap2 is None:
        return None
    change = (gap1 - gap2) / gap2
    if change < float_info.min:
        # log1p(x) ~ x: масштабируем до округления практически нулевого x.
        logarithm = change
    elif change > float_info.max:
        logarithm = log(change.numerator) - log(change.denominator)
    else:
        logarithm = log1p(float(change))
    return Fraction(a) * Fraction(logarithm)


def kapitza_population_time(t1: MaybeNumber, t2: MaybeNumber, a: MaybeNumber,
                            tc: MaybeNumber) -> float | None:
    """Интеграл гиперболической численности по календарному интервалу."""
    return _optional_result(_kapitza_exposure(t1, t2, a, tc), "человеко-время Капицы")


def kapitza_lives(t1: MaybeNumber, t2: MaybeNumber, a: MaybeNumber,
                  tc: MaybeNumber, lifetime: MaybeNumber) -> float | None:
    """Человеко-время Капицы, делённое на принятую длительность жизни."""
    lifetime = number(lifetime, "L", positive=True)
    exposure = _kapitza_exposure(t1, t2, a, tc)
    if lifetime is None or exposure is None:
        return None
    return finite_result(exposure / Fraction(lifetime), "оценка числа жизней")
