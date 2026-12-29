"""Сопоставимые частоты взаимоисключающих сигнатур и спектры W."""

from collections.abc import Sequence
from fractions import Fraction
from math import fsum, log, log1p, sqrt

from ._numeric import MaybeNumber, finite_result, integer, number

Masses = Sequence[MaybeNumber] | None
_LN_2 = log(2)


def _values(values):
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)) or not values:
        raise ValueError("ожидается непустая последовательность масс")
    return values


def normalize(values: Masses) -> tuple[float, ...] | None:
    """Нормировать по сумме масс; неизвестная масса оставляет спектр неизвестным."""
    if values is None:
        return None
    masses = tuple(number(value, "масса", minimum=0) for value in _values(values))
    if None in masses:
        return None
    if all(isinstance(value, int) for value in masses):
        total = sum(masses)
        if total == 0:
            raise ValueError("сумма масс должна быть положительной")
        return tuple(value / total for value in masses)
    exact = tuple(Fraction(value) for value in masses)
    total = sum(exact)
    if total == 0:
        raise ValueError("сумма масс должна быть положительной")
    return tuple(float(value / total) for value in exact)


def heterogeneity(values: Masses) -> float | None:
    """Вероятность разных сигнатур при двух независимых выборках с возвращением."""
    probabilities = normalize(values)
    if probabilities is None:
        return None

    # 2 Σ_{j<i} p_i p_j: малая неоднородность сохраняется при доминирующей роли.
    prefix = 0.0
    contributions = []
    for probability in probabilities:
        contributions.append(2 * probability * prefix)
        prefix += probability
    return min(1.0, fsum(contributions))


def heterogeneity_without_replacement(counts: Sequence[int | None] | None) -> float | None:
    """Вероятность разных сигнатур при выборке без возвращения из полного состава."""
    if counts is None:
        return None
    counts = tuple(integer(value, "число носителей сигнатуры", minimum=0) for value in _values(counts))
    if None in counts:
        return None
    population = sum(counts)
    if population < 2:
        return None
    differing = sum(count * (population - count) for count in counts)
    return differing / (population * (population - 1))


def heterogeneity_multiplier(values: Masses, gamma: MaybeNumber) -> float | None:
    """Множитель скорости при независимом смешивании и весе gamma разных ролей."""
    gamma = number(gamma, "gamma", minimum=0)
    h = heterogeneity(values)
    if h is None or gamma is None:
        return None
    return finite_result(1 + (Fraction(gamma) - 1) * Fraction(h), "множитель неоднородности")


def _js_category(left: float, right: float) -> float:
    mass = left + right
    if mass == 0:
        return 0.0
    x = abs(left - right) / mass
    if x == 1:
        return mass / 2
    if x < 0.001:
        # g(x) = (1+x) ln(1+x) + (1-x) ln(1-x).
        # Члены до x⁶ устраняют вычитание почти равных первых порядков.
        square = x * x
        term = square * (1 + square * (1 / 6 + square / 15))
    else:
        term = (1 + x) * log1p(x) + (1 - x) * log1p(-x)
    return mass * (term / (4 * _LN_2))


def js_divergence(left: Masses, right: Masses) -> float | None:
    """Дивергенция Йенсена — Шеннона в битах по общим категориям."""
    p = normalize(left)
    q = normalize(right)
    if left is not None and right is not None and len(left) != len(right):
        raise ValueError("спектры должны иметь одинаковое число категорий")
    if p is None or q is None:
        return None
    return min(1.0, fsum(_js_category(a, b) for a, b in zip(p, q, strict=True)))


def js_distance(left: Masses, right: Masses) -> float | None:
    """Расстояние между спектрами, равное квадратному корню из JSD."""
    divergence = js_divergence(left, right)
    return None if divergence is None else sqrt(divergence)
