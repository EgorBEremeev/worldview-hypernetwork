"""Точный закон межместных связок и неопределённость их калибровки."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import product
from math import prod
from pathlib import Path

from audit_e05_observation_order import binomial

CROSS_GRID = tuple(Fraction(i, 9) for i in range(10))
MOVE_GRID = tuple(Fraction(i, 4) for i in range(5))
CALIBRATION_SIZES = (8, 24)
TAIL = Fraction(1, 40)
FULL_INTERVAL = (Fraction(0), Fraction(1))
DECISIONS = ("stay", "swap", "ambiguous", "unresolved")


def rates(same_true, same_false, cross_true, cross_false):
    return {
        (True, True): tuple(map(Fraction, same_true)),
        (True, False): tuple(map(Fraction, same_false)),
        (False, True): tuple(map(Fraction, cross_true)),
        (False, False): tuple(map(Fraction, cross_false)),
    }


def calibrated(cross):
    return rates(("3/4", 1), ("1/4", "1/2"), (cross, "3/4"), ("1/2", "1/4"))


def status_law(swap, profile):
    """Первые две координаты относятся к сохраняющим место парам."""
    by_pair = []
    for same_place in (True, True, False, False):
        truth = same_place != swap
        offered, passes = profile[same_place, truth]
        by_pair.append((1 - offered, offered * (1 - passes), offered * passes))
    law = Counter()
    for observations in product(range(3), repeat=4):
        mass = prod(options[status] for options, status in zip(by_pair, observations, strict=True))
        if mass:
            law[observations] = mass
    if sum(law.values()) != 1:
        raise ValueError("Полный закон кандидатных пар не нормирован")
    return law


def accepted_edges(observations):
    return tuple(status == 2 for status in observations)


def declare_matching(edges):
    stay = all(edges[:2])
    swap = all(edges[2:])
    if stay and swap:
        return "ambiguous"
    if stay:
        return "stay"
    if swap:
        return "swap"
    return "unresolved"


def project(law, observable):
    projected = Counter()
    for state, mass in law.items():
        projected[observable(state)] += mass
    return projected


def total_variation(left, right):
    return sum(abs(left[key] - right[key]) for key in left.keys() | right.keys()) / 2


def profile_summary(profile):
    full = tuple(status_law(swap, profile) for swap in (False, True))
    accepted = tuple(project(law, accepted_edges) for law in full)
    decisions = tuple(project(law, declare_matching) for law in accepted)
    distance = tuple(total_variation(*pair) for pair in (full, accepted, decisions))
    if not 0 <= distance[2] <= distance[1] <= distance[0] <= 1:
        raise ValueError("Усечение статусов нарушило порядок расстояний вариации")
    return distance, decisions


def swap_rates(cross):
    # Две межместные пары приняты и хотя бы одна внутриместная отклонена или отсеяна.
    false_swap = Fraction(7, 1024)
    true_swap = Fraction(567, 1024) * cross**2
    return false_swap, true_swap


def movement_set(frequency, cross):
    false_swap, true_swap = swap_rates(cross)
    if false_swap == true_swap:
        return FULL_INTERVAL if frequency == false_swap else None
    move = (frequency - false_swap) / (true_swap - false_swap)
    return (move, move) if 0 <= move <= 1 else None


@cache
def calibration_grid(size, observed):
    candidates = []
    for cross in CROSS_GRID:
        law = binomial(size, cross)
        if sum(law[:observed + 1]) >= TAIL and sum(law[observed:]) >= TAIL:
            candidates.append(cross)
    return tuple(candidates)


def calibration_summary(cross, move, frequency, size):
    covered = Fraction(0)
    empty = Fraction(0)
    full = Fraction(0)
    total_diameter = Fraction(0)
    for count, probability in enumerate(binomial(size, cross)):
        if not probability:
            continue
        compatible = [
            interval
            for candidate in calibration_grid(size, count)
            if (interval := movement_set(frequency, candidate)) is not None
        ]
        if not compatible:
            empty += probability
            continue
        if any(low <= move <= high for low, high in compatible):
            covered += probability
        if FULL_INTERVAL in compatible:
            full += probability
        total_diameter += probability * (
            max(high for _, high in compatible) - min(low for low, _ in compatible)
        )
    if covered < Fraction(19, 20):
        raise ValueError("Покрытие движения ниже заранее заданного порога")
    metrics = {
        "coverage": covered,
        "empty_set_probability": empty,
        "full_interval_probability": full,
        "mean_diameter_given_nonempty": total_diameter / (1 - empty),
    }
    return {key: str(value) for key, value in metrics.items()}


def audit():
    profiles = {
        "calibrated": calibrated(Fraction(7, 9)),
        "same_status": rates(("1/2", "1/2"), ("1/2", "1/2"), ("1/4", "1/2"), ("1/4", "1/2")),
        "same_acceptance": rates(("1/4", 1), ("1/2", "1/2"), ("1/4", 1), ("1/2", "1/2")),
        "within_only": rates(("3/4", 1), ("1/4", "1/2"), (0, "3/4"), (0, "1/4")),
    }
    summaries = {}
    for name, profile in profiles.items():
        tv, declaration = profile_summary(profile)
        if name == "same_status" and tv != (0, 0, 0):
            raise ValueError("Неинформативные статусы различают движение")
        if name == "same_acceptance" and not (tv[0] > 0 and tv[1:] == (0, 0)):
            raise ValueError("Отрицательный контроль усечения принятия не пройден")
        if name == "within_only" and (not tv[0] or any(law["swap"] for law in declaration)):
            raise ValueError("Контроль отсутствия межместных кандидатов не пройден")
        summaries[name] = {
            "tv_full_accepted_matching": tuple(map(str, tv)),
            "declarations": [
                {key: str(law[key]) for key in DECISIONS} for law in declaration
            ],
        }

    all_results = {}
    forced_false, forced_true = swap_rates(Fraction(1))
    for cross in CROSS_GRID:
        distance, decisions = profile_summary(calibrated(cross))
        false_swap, true_swap = swap_rates(cross)
        if (false_swap, true_swap) != tuple(law["swap"] for law in decisions):
            raise ValueError("Перебор и формула вероятности декларации расходятся")
        cross_results = {}
        for move in MOVE_GRID:
            frequency = (1 - move) * false_swap + move * true_swap
            correct_set = FULL_INTERVAL if cross == Fraction(1, 9) else (move, move)
            if movement_set(frequency, cross) != correct_set:
                raise ValueError("Неверное точное множество долей движения")
            cross_results[str(move)] = {
                "swap_frequency": str(frequency),
                "exact_calibration_set": tuple(map(str, correct_set)),
                "assumed_full_proposal_estimate": str(
                    (frequency - forced_false) / (forced_true - forced_false)
                ),
                "finite_calibration": {
                    size: calibration_summary(cross, move, frequency, size)
                    for size in CALIBRATION_SIZES
                },
            }
        all_results[str(cross)] = {
            "tv_full_at_known_calibration": str(distance[0]),
            "panels": cross_results,
        }
    if not Fraction(all_results["1/9"]["tv_full_at_known_calibration"]):
        raise ValueError("Полный закон должен отличаться при критическом агрегате")

    return {
        "experiment_id": "E11",
        "component": "candidate_calibration",
        "protocol_version": "0.1.0",
        "evidence_level": "A",
        "profiles": summaries,
        "calibration": all_results,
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
