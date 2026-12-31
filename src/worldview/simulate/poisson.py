"""Пуассоновская лог-линейная регрессия для малого числа признаков."""

from dataclasses import dataclass
from math import exp, expm1, fsum, isfinite, log, sqrt


@dataclass(frozen=True)
class Observation:
    features: tuple[float, ...]
    count: int
    log_offset: float


@dataclass(frozen=True)
class PoissonFit:
    coefficients: tuple[float, ...]
    iterations: int
    gradient_per_row: float


def _dot(left, right):
    return fsum(a * b for a, b in zip(left, right, strict=True))


def _solve_positive_definite(matrix, right):
    # Диагональное масштабирование удерживает диагональ нормальной системы на единице.
    scale = [sqrt(matrix[i][i]) for i in range(len(right))]
    lower = []
    for i, row in enumerate(matrix):
        entries = []
        for j in range(i):
            residual = row[j] / (scale[i] * scale[j]) - _dot(entries, lower[j][:j])
            entries.append(residual / lower[j][j])
        diagonal = 1.0 - _dot(entries, entries)
        if diagonal <= 0 or not isfinite(diagonal):
            raise ValueError("E06: не удалось разложить информационную матрицу Пуассона")
        lower.append([*entries, sqrt(diagonal)])

    forward = []
    for i, row in enumerate(lower):
        forward.append((right[i] / scale[i] - _dot(row[:i], forward)) / row[i])
    backward = [0.0] * len(right)
    for i in reversed(range(len(right))):
        later = fsum(lower[j][i] * backward[j] for j in range(i + 1, len(right)))
        backward[i] = (forward[i] - later) / lower[i][i]
    return tuple(value / unit for value, unit in zip(backward, scale, strict=True))


def predict_poisson(coefficients, row):
    eta = row.log_offset + _dot(coefficients, row.features)
    if not isfinite(eta):
        raise ValueError("E06: неконечный линейный прогноз Пуассона")
    try:
        mean = exp(eta)
    except OverflowError as error:
        raise ValueError("E06: неконечная прогнозная интенсивность") from error
    if mean <= 0:
        raise ValueError("E06: неположительная прогнозная интенсивность")
    return eta, mean


def _objective_gain(rows, means, coefficients, change, ridge):
    # Прямые приращения не вычитают почти одинаковые суммарные логарифмические счёты.
    terms = []
    for row, mean in zip(rows, means, strict=True):
        delta = _dot(change, row.features)
        terms.append(row.count * delta - mean * expm1(delta))
    penalty = ridge * fsum(
        delta * (value + delta / 2)
        for value, delta in zip(coefficients[1:], change[1:], strict=True)
    )
    return fsum(terms) - penalty


def fit_poisson(rows, *, ridge, gradient_tolerance, max_iterations):
    """Максимизирует условный счёт со штрафом на наклоны и известным offset."""
    if not rows:
        raise ValueError("E06: для регрессии Пуассона нужны обучающие строки")
    columns = tuple(zip(*(row.features for row in rows), strict=True))
    penalties = (0.0, *((ridge,) * (len(columns) - 1)))
    intercept = log(
        (sum(row.count for row in rows) + 0.5) / (fsum(exp(row.log_offset) for row in rows) + 0.5)
    )
    coefficients = (intercept, *((0.0,) * (len(columns) - 1)))
    means = [predict_poisson(coefficients, row)[1] for row in rows]

    for iteration in range(max_iterations + 1):
        residuals = [row.count - mean for row, mean in zip(rows, means, strict=True)]
        gradient = [
            _dot(residuals, column) - penalty * value
            for column, penalty, value in zip(columns, penalties, coefficients, strict=True)
        ]
        maximum = max(map(abs, gradient)) / len(rows)
        if maximum <= gradient_tolerance:
            return PoissonFit(coefficients, iteration, maximum)
        if iteration == max_iterations:
            break

        weighted = [[value * mean for value, mean in zip(column, means, strict=True)] for column in columns]
        information = [
            [_dot(column, other) for other in weighted]
            for column in columns
        ]
        for index, penalty in enumerate(penalties):
            information[index][index] += penalty
        direction = _solve_positive_definite(information, gradient)
        gain = _dot(gradient, direction)
        if gain <= 0 or not isfinite(gain):
            raise ValueError("E06: некорректное направление шага Пуассона")

        step = 1.0
        while step >= 2.0 ** -52:
            candidate = tuple(value + step * delta for value, delta in zip(coefficients, direction, strict=True))
            change = tuple(new - old for new, old in zip(candidate, coefficients, strict=True))
            try:
                improvement = _objective_gain(rows, means, coefficients, change, ridge)
                if improvement >= 0.0001 * step * gain:
                    means = [predict_poisson(candidate, row)[1] for row in rows]
                    coefficients = candidate
                    break
            except (ValueError, OverflowError):
                pass
            step *= 0.5
        else:
            raise ValueError("E06: не найден допустимый шаг регрессии Пуассона")

    raise ValueError(f"E06: регрессия Пуассона не сошлась за {max_iterations} итераций (градиент на строку {maximum:.6g})")


def poisson_sample(rate, rng):
    # Количество единичных пуассоновских приходов до модельного времени rate.
    time = rng.expovariate(1.0)
    count = 0
    while time <= rate:
        count += 1
        time += rng.expovariate(1.0)
    return count
