"""Точный перенос прогноза E05 между архивными профилями."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import product
from math import prod
from pathlib import Path

from audit_e05_observation_order import TYPES, binomial, pair_counts

HALF = Fraction(1, 2)
LOW = Fraction(1, 4)
HIGH = Fraction(3, 4)
PROFILES = {
    "low": (LOW,) * 4,
    "middle": (HALF,) * 4,
    "high": (HIGH,) * 4,
    "early": (HIGH, HIGH, LOW, LOW),
    "late": (LOW, LOW, HIGH, HIGH),
}
SWITCH = (Fraction(0), LOW, HALF, HIGH, Fraction(1))
HISTORIES = tuple(product(range(2), repeat=4))
PAIRS = tuple(sorted(pair_counts(TYPES[0], (1,) * 4)))


@cache
def count_distribution(probabilities):
    """Распределение числа сохранённых событий одного вида."""
    counts = [Fraction(1)]
    for q in probabilities:
        updated = [Fraction(0)] * (len(counts) + 1)
        for count, mass in enumerate(counts):
            updated[count] += mass * (1 - q)
            updated[count + 1] += mass * q
        counts = updated
    return tuple((count, mass) for count, mass in enumerate(counts) if mass)


@cache
def type_projection(kind, probabilities):
    count_law = count_distribution(probabilities)
    projected = []
    for four_counts in product(count_law, repeat=4):
        counts, masses = zip(*four_counts, strict=True)
        pairs = pair_counts(TYPES[kind], counts)
        projected.append((tuple(pairs[pair] for pair in PAIRS), prod(masses)))
    return tuple(projected)


@cache
def aggregate_projection(profile_a, profile_b):
    law = Counter()
    for (pairs_a, mass_a), (pairs_b, mass_b) in product(
        type_projection(0, profile_a), type_projection(1, profile_b)
    ):
        observation = tuple(a + b for a, b in zip(pairs_a, pairs_b, strict=True))
        law[observation] += mass_a * mass_b
    return law


def aggregate_for_history(history, profile):
    by_type = [
        tuple(sorted(q for state, q in zip(history, profile, strict=True) if state == kind))
        for kind in range(2)
    ]
    return aggregate_projection(*by_type)


def ordered_for_history(history, profile):
    """Полная информация о типе окна или единый признак неоднозначности."""
    choices = []
    for state, q in zip(history, profile, strict=True):
        ambiguous = q**4 + (1 - q)**4
        choices.append(((-1, ambiguous), (state, 1 - ambiguous)))
    law = {}
    for observations in product(*choices):
        states, masses = zip(*observations, strict=True)
        mass = prod(masses)
        if mass:
            law[states] = mass
    return law


def ordered_gain_formula(switch, profile):
    """Формула по последнему наблюдаемому типу и длине оставшегося лага."""
    gain = Fraction(0)
    no_later_observation = Fraction(1)
    for lag, q in enumerate(reversed(profile)):
        ambiguous = q**4 + (1 - q)**4
        attenuation = (1 - 2 * switch) ** (2 * lag)
        gain += no_later_observation * (1 - ambiguous) * attenuation / 16
        no_later_observation *= ambiguous
    return gain


def history_weights(switch):
    for history in HISTORIES:
        changes = sum(first != second for first, second in zip(history, history[1:]))
        mass = HALF * switch**changes * (1 - switch)**(3 - changes)
        if mass:
            yield history, mass


def joint_law(switch, profile, observation_law):
    joint = (Counter(), Counter())
    for history, history_mass in history_weights(switch):
        conditional = observation_law(history, profile)
        if sum(conditional.values()) != 1:
            raise ValueError("Условное распределение наблюдения не нормировано")
        for observation, observation_mass in conditional.items():
            joint[history[-1]][observation] += history_mass * observation_mass
    if any(sum(distribution.values()) != HALF for distribution in joint):
        raise ValueError("Нарушена равновероятность конечных типов")
    return joint


def predictions(law, outcome_probabilities=(LOW, HIGH)):
    left, right = law
    p_left, p_right = outcome_probabilities
    forecasts = {}
    for key in left.keys() | right.keys():
        mass = left[key] + right[key]
        forecasts[key] = (mass, (left[key] * p_left + right[key] * p_right) / mass)
    return forecasts


def score(source, target):
    if source.keys() != target.keys():
        raise ValueError("Опоры архивов источника и назначения расходятся")
    risk = Fraction(0)
    optimal_gain = Fraction(0)
    regret = Fraction(0)
    for key, (mass, actual) in target.items():
        forecast = source[key][1]
        risk += mass * (actual * (1 - forecast)**2 + (1 - actual) * forecast**2)
        optimal_gain += mass * (actual - HALF)**2
        regret += mass * (forecast - actual)**2
    gain = LOW - risk
    if gain != optimal_gain - regret:
        raise ValueError("Не выполнено разложение риска")
    return gain, regret


def check_exchangeability(joint, profile):
    """При iid-типах и постоянном q доля B инвариантна к перестановке окон."""
    numerator = Counter()
    for history in HISTORIES:
        for observation, mass in aggregate_for_history(history, profile).items():
            numerator[observation] += sum(history) * mass / 64
    left, right = joint
    if any(numerator[key] != right[key] for key in left.keys() | right.keys()):
        raise ValueError("Суммарный прогноз не согласуется с обменностью окон")


def check_controls():
    complete = [pair_counts(triples, (1,) * 4) for triples in TYPES]
    if complete[0] != complete[1] or set(complete[0].values()) != {1} or len(PAIRS) != 12:
        raise ValueError("Эталонные полные проекции различаются")
    empty = (0,) * len(PAIRS)
    all_pairs = (1,) * len(PAIRS)
    for q in {q for profile in PROFILES.values() for q in profile}:
        for kind in range(2):
            full = dict(type_projection(kind, (q,)))
            ambiguous = full[empty] + full[all_pairs]
            ordered = ordered_for_history((kind,) * 4, (q,) * 4)
            if ambiguous != (q**4 + (1 - q)**4) or ordered[(-1,) * 4] != ambiguous**4:
                raise ValueError("Покадровый признак не воспроизводит полное наблюдение")
        common = set(dict(type_projection(0, (q,)))) & set(dict(type_projection(1, (q,))))
        if common != {empty, all_pairs}:
            raise ValueError("Неверное пересечение опор покадрового наблюдения")
    for switch in SWITCH:
        for profile in ((Fraction(0),) * 4, (Fraction(1),) * 4):
            for law in (aggregate_for_history, ordered_for_history):
                forecast = predictions(joint_law(switch, profile, law))
                if score(forecast, forecast) != (0, 0):
                    raise ValueError("Полный или пустой архив дал различие типов")


def audit():
    check_controls()
    results = {}
    for switch in SWITCH:
        forecasts = {"aggregate": {}, "ordered": {}}
        for mode, observation_law in (
            ("aggregate", aggregate_for_history),
            ("ordered", ordered_for_history),
        ):
            for name, profile in PROFILES.items():
                joint = joint_law(switch, profile, observation_law)
                if switch == HALF and mode == "aggregate" and len(set(profile)) == 1:
                    check_exchangeability(joint, profile)
                control = predictions(joint, (HALF, HALF))
                if score(control, control) != (0, 0):
                    raise ValueError("Независимый исход дал выигрыш")
                forecasts[mode][name] = predictions(joint)

        results[str(switch)] = {}
        for source, target in product(PROFILES, repeat=2):
            row = {}
            for mode, mode_forecasts in forecasts.items():
                target_forecast = mode_forecasts[target]
                gain, regret = score(mode_forecasts[source], target_forecast)
                row[mode] = {"gain": str(gain), "regret": str(regret)}
            ordered_gain = Fraction(row["ordered"]["gain"])
            if ordered_gain != ordered_gain_formula(switch, PROFILES[target]):
                raise ValueError("Покадровый прогноз расходится с формулой по лагу")
            if Fraction(row["ordered"]["regret"]) != 0:
                raise ValueError("Архив изменил прогноз по последнему наблюдаемому типу")
            if source == target:
                if any(Fraction(metrics["regret"]) for metrics in row.values()):
                    raise ValueError("Потери при совпадающем профиле")
                aggregate_gain = Fraction(row["aggregate"]["gain"])
                if not 0 <= aggregate_gain <= ordered_gain <= Fraction(1, 16):
                    raise ValueError("Нарушены границы выигрыша при совпадающем профиле")
                if switch == HALF:
                    q = PROFILES[target][-1]
                    if ordered_gain != (1 - q**4 - (1 - q)**4) / 16:
                        raise ValueError("Сбой одноконного эталона для независимых окон")
                if switch == 0 and target == "middle":
                    ambiguous = sum(prob**4 for prob in binomial(4, HALF))
                    if aggregate_gain != (1 - ambiguous) / 16:
                        raise ValueError("Не воспроизведён эталон фиксированного типа")
            results[str(switch)][f"{source}->{target}"] = row

    return {
        "experiment_id": "E05",
        "component": "archive_transfer",
        "protocol_version": "0.1.0",
        "evidence_level": "A",
        "profiles": {key: list(map(str, q)) for key, q in PROFILES.items()},
        "controls": {
            "complete_or_empty_event_archive_gain": "0",
            "independent_pair_retention_gain": "0",
            "independent_W_gain": "0",
        },
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Файл результата JSON")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(audit(), ensure_ascii=False, indent=2) + "\n"
    args.out.write_bytes(data.encode("utf-8"))


if __name__ == "__main__":
    main()
