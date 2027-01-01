"""Точный контроль сочетаний на контактах с фиксированным бюджетом."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from itertools import permutations, product
from math import comb, factorial
from pathlib import Path

SIZES = (2, 4, 8, 16, 32, 64)
COMPATIBILITY = ("all", "same_subtype", "only_zero", "none")
MATCHINGS = ("aligned", "spread", "random")
SUCCESS = Fraction(1, 10)


def admissible_subtypes(size, rule):
    if rule == "all":
        return tuple(product(range(size), repeat=2))
    if rule == "same_subtype":
        return tuple((label, label) for label in range(size))
    if rule == "only_zero":
        return ((0, 0),)
    if rule == "none":
        return ()
    raise ValueError(f"Неизвестный режим совместимости: {rule}")


def group_cell_law(size, matching):
    contacts = size**2
    if matching == "aligned":
        return {0: contacts - size, size: size}
    if matching == "spread":
        return {1: contacts}
    if matching != "random":
        raise ValueError(f"Неизвестное паросочетание: {matching}")
    possible_matches = comb(contacts, size)
    return {
        count: contacts
        * Fraction(comb(size, count) * comb(contacts - size, size - count), possible_matches)
        for count in range(size + 1)
    }


def combination_law(size, shared, subtypes, group_cells):
    shared_endpoints = Counter(
        int(left < shared) + int(right < shared) for left, right in subtypes
    )
    law = Counter()
    if shared_endpoints[2]:
        law[size**2] += shared_endpoints[2]
    if shared_endpoints[1]:
        law[size] += size * shared_endpoints[1]
    if shared_endpoints[0]:
        for count, cells in group_cells.items():
            if count and cells:
                law[count] += shared_endpoints[0] * cells
    if sum(count * mass for count, mass in law.items()) != size**2 * len(subtypes):
        raise ValueError("Кратности сочетаний не согласуются с весами контактов")
    return law


def explicit_histogram(contacts, shared, subtypes):
    combinations = Counter()
    for (left_group, _), (right_group, _) in contacts:
        for left_label, right_label in subtypes:
            left_context = (None if left_label < shared else left_group, left_label)
            right_context = (None if right_label < shared else right_group, right_label)
            combinations[left_context, right_context] += 1
    return Counter(combinations.values())


def check_small_graphs():
    random_duplication = {}
    for size in (2, 4):
        people = tuple(product(range(size), repeat=2))
        swapped = tuple((index, group) for group, index in people)
        if set(swapped) != set(people):
            raise ValueError("Развёрнутая схема не является паросочетанием")
        for shared, rule in product((0, size // 2, size), COMPATIBILITY):
            subtypes = admissible_subtypes(size, rule)
            for matching, right_people in (("aligned", people), ("spread", swapped)):
                explicit = explicit_histogram(zip(people, right_people, strict=True), shared, subtypes)
                analytical = combination_law(
                    size, shared, subtypes, group_cell_law(size, matching)
                )
                if explicit != analytical:
                    raise ValueError("Явный граф расходится с точным распределением сочетаний")
            if size == 2:
                counts = Counter()
                weighted_ratio = Fraction(0)
                opportunities = len(people) * len(subtypes)
                for right_people in permutations(people):
                    histogram = explicit_histogram(
                        zip(people, right_people, strict=True), shared, subtypes
                    )
                    counts.update(histogram)
                    if opportunities:
                        weighted_ratio += Fraction(opportunities, sum(histogram.values()))
                random_histogram = {
                    multiplicity: Fraction(count, factorial(len(people)))
                    for multiplicity, count in counts.items()
                }
                if random_histogram != combination_law(
                    size, shared, subtypes, group_cell_law(size, "random")
                ):
                    raise ValueError("Перебор паросочетаний расходится с гипергеометрическим законом")
                random_duplication[shared, rule] = (
                    str(weighted_ratio / factorial(len(people))) if opportunities else None
                )
    return random_duplication


def expected_events(law, attempt_probability):
    first = Fraction(0)
    repeated = Fraction(0)
    for count, multiplicity in law.items():
        probability = 1 - (1 - attempt_probability)**count
        first += multiplicity * probability
        repeated += multiplicity * probability**2
    if not 0 <= repeated <= first <= sum(law.values()):
        raise ValueError("Ожидаемые появление и повтор нарушили границы")
    return first, repeated


def report_value(value, exact):
    return str(value) if exact else format(float(value), ".14g")


def summarize(size, weight, law):
    contact_count = size**2
    opportunities = contact_count * weight
    distinct = sum(law.values())
    attempt_probabilities = {
        "all_trials": SUCCESS,
        "one_trial": SUCCESS / weight if weight else Fraction(0),
    }
    outcomes = {}
    for mode, attempt_probability in attempt_probabilities.items():
        first, repeated = expected_events(law, attempt_probability)
        if mode == "one_trial" and first > SUCCESS * contact_count:
            raise ValueError("Режим одного испытания превысил ожидаемый бюджет успешных попыток")
        outcomes[mode] = {
            "first": report_value(first, size <= 4),
            "repeated": report_value(repeated, size <= 4),
            "repeat_per_first": report_value(repeated / first, size <= 4) if first else None,
        }
    return {
        "opportunity_multiplicity": opportunities,
        "distinct_opportunities": str(distinct),
        "opportunities_per_expected_distinct": str(Fraction(opportunities) / distinct) if distinct else None,
        "expected_labels_by_contact_count": {count: str(mass) for count, mass in sorted(law.items())},
        "outcomes": outcomes,
    }


def audit():
    random_duplication = check_small_graphs()
    grid = {}
    for size in SIZES:
        group_laws = {matching: group_cell_law(size, matching) for matching in MATCHINGS}
        for law in group_laws.values():
            if sum(law.values()) != size**2:
                raise ValueError("Число ячеек групп не согласуется с размером")
            if sum(count * mass for count, mass in law.items()) != size**2:
                raise ValueError("Кратность ячеек групп не согласуется с J")

        rows = {}
        for shared in (0, size // 2, size):
            rows[shared] = {}
            for rule in COMPATIBILITY:
                subtypes = admissible_subtypes(size, rule)
                laws = {
                    matching: combination_law(size, shared, subtypes, group_law)
                    for matching, group_law in group_laws.items()
                }
                if shared == size and not laws["aligned"] == laws["spread"] == laws["random"]:
                    raise ValueError("При общем репертуаре смена графа дала искусственное различие")
                if shared == 0 and rule == "all":
                    if (sum(laws["aligned"].values()), sum(laws["spread"].values())) != (
                        size**3, size**4
                    ):
                        raise ValueError("Нарушена степенная проверка различных сочетаний")
                summaries = {
                    matching: summarize(size, len(subtypes), law)
                    for matching, law in laws.items()
                }
                if size == 2:
                    summaries["random"]["expected_within_matching_duplication_ratio"] = (
                        random_duplication[shared, rule]
                    )
                rows[shared][rule] = summaries
        grid[size] = {
            "population": 2 * size**2,
            "contacts_per_window": size**2,
            "number_of_shared_subtypes": rows,
        }

    return {
        "experiment_id": "E04",
        "component": "combinatorial_productivity",
        "protocol_version": "0.1.0",
        "evidence_level": "A",
        "probability_of_success_per_attempt": str(SUCCESS),
        "exact_small_m_through": 4,
        "large_m_output_precision_significant_digits": 14,
        "results": grid,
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
