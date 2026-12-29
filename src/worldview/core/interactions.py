"""Потоки событий и участий на единицу календарного времени."""

from collections.abc import Iterable, Hashable, Set
from dataclasses import dataclass
from fractions import Fraction
from math import comb

from ._numeric import MaybeNumber, finite_result, integer, number


def combinations(n: int | None, k: int | None) -> int | None:
    """Точное количество потенциальных неупорядоченных наборов размера k."""
    n = integer(n, "N", minimum=0)
    k = integer(k, "k", minimum=0)
    if n is None or k is None:
        return None
    return comb(n, k)


def pair_intensity(n: int | None, q: MaybeNumber = 1) -> float | None:
    """Ожидаемые парные события на единицу времени при частоте q на пару."""
    n = integer(n, "N", minimum=0)
    q = number(q, "q", minimum=0)
    if q == 0 or n in (0, 1):
        return 0.0
    if n is None or q is None:
        return None
    return finite_result(comb(n, 2) * Fraction(q), "J")


def _rate_fraction(n, participation, kstar):
    if n is None or n == 0 or participation is None or kstar is None:
        return None
    return Fraction(participation) / (Fraction(n) * Fraction(kstar))


def _rate(n, participation, kstar):
    result = _rate_fraction(n, participation, kstar)
    return None if result is None else finite_result(result, "v")


def clock_rate(n: MaybeNumber, j: MaybeNumber, kstar: MaybeNumber = 1) -> float | None:
    """Безразмерная скорость по парному потоку, с двумя участиями на событие."""
    n = number(n, "N", minimum=0)
    j = number(j, "J", minimum=0)
    kstar = number(kstar, "Kstar", positive=True)
    participation = None if j is None else 2 * Fraction(j)
    return _rate(n, participation, kstar)


@dataclass(frozen=True, slots=True)
class SocietyComparison:
    local_j: float | None
    cross_j: float | None
    total_j: float | None
    local_rate: float | None
    combined_rate: float | None
    rate_ratio: float | None
    epoch_duration_ratio: float | None
    asymptotic_rate_ratio: float | None
    asymptotic_duration_ratio: float | None


def two_societies(n: int | None, eta: MaybeNumber, q: MaybeNumber = 1,
                  kstar: MaybeNumber = 1) -> SocietyComparison:
    """Потоки двух равных групп и отношения скоростей при связности eta."""
    n = integer(n, "n", minimum=0)
    eta = number(eta, "eta", minimum=0)
    if eta is not None and eta > 1:
        raise ValueError("eta: ожидается значение от 0 до 1")
    q = number(q, "q", minimum=0)
    kstar = number(kstar, "Kstar", positive=True)

    local = None
    if q == 0 or n in (0, 1):
        local = Fraction(0)
    elif n is not None and q is not None:
        local = comb(n, 2) * Fraction(q)

    cross = None
    if eta == 0 or q == 0 or n == 0:
        cross = Fraction(0)
    elif eta is not None and q is not None and n is not None:
        cross = n**2 * Fraction(q) * Fraction(eta)

    total = None if local is None or cross is None else 2 * local + cross
    combined_n = None if n is None else 2 * n
    ratio = duration = asymptotic = asymptotic_duration = None
    if q is not None and q > 0 and eta is not None:
        limit = 1 + Fraction(eta)
        asymptotic = float(limit)
        asymptotic_duration = float(1 / limit)
        if n is not None and n > 1:
            exact = 1 + Fraction(eta) * Fraction(n, n - 1)
            ratio = float(exact)
            duration = float(1 / exact)
    return SocietyComparison(
        local_j=None if local is None else finite_result(local, "J внутри группы"),
        cross_j=None if cross is None else finite_result(cross, "J между группами"),
        total_j=None if total is None else finite_result(total, "J двух групп"),
        local_rate=_rate(n, None if local is None else 2 * local, kstar),
        combined_rate=_rate(combined_n, None if total is None else 2 * total, kstar),
        rate_ratio=ratio,
        epoch_duration_ratio=duration,
        asymptotic_rate_ratio=asymptotic,
        asymptotic_duration_ratio=asymptotic_duration,
    )


def order_clock_rate(n: int | None, k: int | None, q: MaybeNumber = 1,
                     kstar: MaybeNumber = 1) -> float | None:
    """Скорость порядка k при одинаковой частоте q на каждый k-набор."""
    n = integer(n, "N", minimum=0)
    k = integer(k, "k", minimum=1)
    q = number(q, "q", minimum=0)
    kstar = number(kstar, "Kstar", positive=True)
    if n is None or n == 0 or k is None or kstar is None:
        return None
    opportunities = comb(n - 1, k - 1)
    if opportunities == 0 or q == 0:
        return 0.0
    if q is None:
        return None
    return finite_result(opportunities * Fraction(q) / Fraction(kstar), "v порядка k")


@dataclass(frozen=True, slots=True)
class OrderDoubling:
    exact: float | None
    asymptotic: int | None


def doubling_effect(n: int | None, k: int | None) -> OrderDoubling:
    """Отношение скоростей при удвоении размера и предел при фиксированном k."""
    n = integer(n, "N", minimum=0)
    k = integer(k, "k", minimum=1)
    if k is None:
        return OrderDoubling(None, None)
    if n is None or n < k:
        return OrderDoubling(None, 2 ** (k - 1))
    ratio = Fraction(comb(2 * n - 1, k - 1), comb(n - 1, k - 1))
    return OrderDoubling(finite_result(ratio, "отношение скоростей"), 2 ** (k - 1))


@dataclass(frozen=True, slots=True)
class Event:
    """Состав одного события или класса событий, если задана их частота."""

    participants: frozenset[Hashable]
    frequency: MaybeNumber = 1
    weight: MaybeNumber = 1

    def __post_init__(self):
        if not isinstance(self.participants, frozenset) or not self.participants:
            raise ValueError("participants: ожидается непустой frozenset идентификаторов")
        if None in self.participants:
            raise ValueError("participants: идентификатор участника не может быть неизвестен")
        number(self.frequency, "frequency", minimum=0)
        number(self.weight, "weight", minimum=0)


def participation_flow(events: Iterable[Event] | None, region: Set[Hashable] | None = None) -> float | None:
    """Сумма взвешенных участий внутри области; region=None охватывает всех."""
    if region is not None and not isinstance(region, Set):
        raise ValueError("region: ожидается множество идентификаторов или None для всей системы")
    if events is None:
        return None
    total = Fraction(0)
    unknown = False
    for event in events:
        if not isinstance(event, Event):
            raise ValueError("events: ожидаются объекты Event")
        count = len(event.participants if region is None else event.participants & region)
        if count == 0 or event.frequency == 0 or event.weight == 0:
            continue
        if event.frequency is None or event.weight is None:
            unknown = True
        else:
            total += count * Fraction(event.frequency) * Fraction(event.weight)
    return None if unknown else finite_result(total, "поток участий")


def participation_clock_rate(n: MaybeNumber, flow: MaybeNumber, kstar: MaybeNumber = 1) -> float | None:
    """Безразмерная скорость по потоку участий заданной области."""
    n = number(n, "N", minimum=0)
    flow = number(flow, "поток участий", minimum=0)
    kstar = number(kstar, "Kstar", positive=True)
    return _rate(n, flow, kstar)
