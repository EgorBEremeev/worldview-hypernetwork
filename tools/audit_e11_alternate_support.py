"""Точный контроль порождения, смены опоры и потери наблюдения E11."""

import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

HALF = Fraction(1, 2)
THREE_QUARTERS = Fraction(3, 4)
BUDGETS = tuple(Fraction(number, 4) for number in range(5))
STATES = ("N", "O", "A", "L")
PROFILES = ("continuous", "delayed", "interrupted", "absent")
MODES = 128
LAST_ORIGIN_AVAILABLE = 8
LAST_INTERRUPTION = 12
HORIZON = 16


def support(window, profile):
    origin = window <= LAST_ORIGIN_AVAILABLE or window > LAST_INTERRUPTION
    alternate = (
        profile == "continuous"
        or profile == "delayed" and window > LAST_ORIGIN_AVAILABLE
        or profile == "interrupted" and origin
    )
    return origin, alternate


def transitions(window, profile, allocation):
    origin, alternate = support(window, profile)
    birth = (1 - allocation) * HALF if origin else Fraction(0)
    survival_origin = THREE_QUARTERS if origin else Fraction(0)
    switch = THREE_QUARTERS * allocation if alternate else Fraction(0)
    survival_alternate = THREE_QUARTERS + Fraction(3, 16) * allocation
    fallback = {"O": survival_origin, "L": 1 - survival_origin}
    return {
        "N": {"N": 1 - birth, "O": birth},
        "L": {"L": 1 - birth, "O": birth},
        "O": {
            "O": survival_origin * (1 - switch),
            "A": survival_origin * switch,
            "L": 1 - survival_origin,
        },
        "A": {"A": survival_alternate, "L": 1 - survival_alternate} if alternate else fallback,
    }


def active(mass):
    return mass["O"] + mass["A"]


def exact_trajectory(profile, allocation):
    mass = Counter({"N": Fraction(1)})
    trajectory = []
    for window in range(1, HORIZON + 1):
        outcomes = transitions(window, profile, allocation)
        flows = Counter()
        new_mass = Counter()
        for source, row in outcomes.items():
            if sum(row.values()) != 1 or any(probability < 0 for probability in row.values()):
                raise ValueError("Недопустимый ряд переходов")
            for target, probability in row.items():
                contribution = mass[source] * probability
                flows[source, target] = contribution
                new_mass[target] += contribution
        first = flows["N", "O"]
        restart = flows["L", "O"]
        loss = flows["O", "L"] + flows["A", "L"]
        if sum(new_mass.values()) != 1 or active(mass) + first + restart - loss != active(new_mass):
            raise ValueError("Нарушена нормировка или баланс активных форм")
        if mass["N"] - new_mass["N"] != first:
            raise ValueError("Первые появления не согласуются с убытием N")
        if LAST_ORIGIN_AVAILABLE < window <= LAST_INTERRUPTION and (first or restart):
            raise ValueError("Во время перерыва появление форм должно быть невозможно")
        trajectory.append({
            "window": window,
            "mass": new_mass,
            "flows": {
                "first_start": first,
                "restart": restart,
                "loss": loss,
                "acquired_alternate": flows["O", "A"],
                "returned_to_origin": flows["A", "O"],
            },
        })
        mass = new_mass
    return trajectory


def primary_archive_prefix(profile, allocation):
    joint = {((), "N"): Fraction(1)}
    for window in range(1, LAST_INTERRUPTION + 1):
        capture = HALF if window <= LAST_ORIGIN_AVAILABLE else Fraction(0)
        matrix = transitions(window, profile, allocation)
        updated = Counter()
        for (observations, state), mass in joint.items():
            for new_state, transition in matrix[state].items():
                if not transition:
                    continue
                positivity = capture if new_state in ("O", "A") else Fraction(0)
                updated[observations + (0,), new_state] += mass * transition * (1 - positivity)
                if positivity:
                    updated[observations + (1,), new_state] += mass * transition * positivity
        joint = updated
    marginal = Counter()
    for (observations, _), mass in joint.items():
        marginal[observations] += mass
    if sum(marginal.values()) != 1:
        raise ValueError("Закон первичного архива не нормирован")
    return marginal


def summarize(trajectory, profile, allocation):
    at_8 = trajectory[LAST_ORIGIN_AVAILABLE - 1]["mass"]
    at_12 = trajectory[LAST_INTERRUPTION - 1]["mass"]
    at_16 = trajectory[-1]["mass"]
    starts_8 = sum(row["flows"]["first_start"] for row in trajectory[:LAST_ORIGIN_AVAILABLE])
    restarts_final = sum(row["flows"]["restart"] for row in trajectory[LAST_INTERRUPTION:])
    for window in range(LAST_ORIGIN_AVAILABLE + 1, LAST_INTERRUPTION + 1):
        _, alternative = support(window, profile)
        expected = at_8["A"] * (THREE_QUARTERS + Fraction(3, 16) * allocation) ** (
            window - LAST_ORIGIN_AVAILABLE
        ) if alternative else Fraction(0)
        if active(trajectory[window - 1]["mass"]) != expected:
            raise ValueError("Формула сохранения в перерыве не совпала с прослеживанием состояний")
    if allocation == 1 and any(active(row["mass"]) for row in trajectory):
        raise ValueError("Без бюджета на запуск появилась форма")
    if not allocation and any(row["mass"]["A"] for row in trajectory):
        raise ValueError("Альтернативная опора приобретена без выделенной возможности")
    return {
        "first_starts_by_8": starts_8,
        "active_8": active(at_8),
        "alternate_8": at_8["A"],
        "active_12_and_uninterrupted_from_8": active(at_12),
        "active_16": active(at_16),
        "restarts_13_to_16": restarts_final,
        "extra_archive_positive_12": HALF * active(at_12),
    }


def as_expected_counts(values):
    return {key: str(MODES * mass) for key, mass in values.items()}


def audit():
    results = {}
    observation_checks = {}
    for allocation in BUDGETS:
        profiles = {}
        for profile in PROFILES:
            trajectory = exact_trajectory(profile, allocation)
            profiles[profile] = {
                "summary": as_expected_counts(summarize(trajectory, profile, allocation)),
                "series": [{
                    "window": row["window"],
                    "expected_modes": as_expected_counts({state: row["mass"][state] for state in STATES}),
                    "expected_flows": as_expected_counts(row["flows"]),
                } for row in trajectory],
            }
        continuous = primary_archive_prefix("continuous", allocation)
        interrupted = primary_archive_prefix("interrupted", allocation)
        if continuous != interrupted:
            raise ValueError("Первичный архив различил закрытые для наблюдения окна")
        extra_count_continuous = Fraction(profiles["continuous"]["summary"]["extra_archive_positive_12"])
        extra_count_interrupted = Fraction(profiles["interrupted"]["summary"]["extra_archive_positive_12"])
        extra = abs(extra_count_continuous - extra_count_interrupted) / MODES
        if (extra > 0) != (0 < allocation < 1):
            raise ValueError("Не пройдена проверка различения по независимому каналу")
        observation_checks[str(allocation)] = {
            "primary_prefix_tv": "0",
            "primary_prefix_support_size": len(continuous),
            "secondary_12_tv": str(extra),
        }
        results[str(allocation)] = profiles
    return {
        "experiment_id": "E11",
        "component": "alternate_support",
        "protocol_version": "0.1.0",
        "evidence_level": "A",
        "mode_count": MODES,
        "counts_are_expectations": True,
        "observation_checks_continuous_vs_interrupted": observation_checks,
        "results_by_allocation": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Файл результата JSON")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(audit(), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    with args.out.open("xb") as destination:
        destination.write(data)
    print(f'E11: SHA-256={hashlib.sha256(data).hexdigest()}')


if __name__ == "__main__":
    main()
