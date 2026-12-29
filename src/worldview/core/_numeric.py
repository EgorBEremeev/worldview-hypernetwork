"""Общие проверки чисел и преобразование конечных результатов."""

import math

Number = int | float
MaybeNumber = Number | None


def number(value: MaybeNumber, name: str, *, minimum: int | None = None,
           positive: bool = False) -> MaybeNumber:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: ожидается число")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name}: ожидается конечное число")
    if positive and value <= 0:
        raise ValueError(f"{name}: ожидается положительное число")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name}: минимально допустимое значение {minimum}")
    return value


def integer(value: int | None, name: str, *, minimum: int | None = None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name}: ожидается целое число")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name}: минимально допустимое значение {minimum}")
    return value


def finite_result(value, name: str) -> float:
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{name}: результат не помещается в конечное число float") from error
    if not math.isfinite(result):
        raise ValueError(f"{name}: результат не помещается в конечное число float")
    return result
