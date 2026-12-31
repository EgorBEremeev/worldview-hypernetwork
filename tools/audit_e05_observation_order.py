"""Точный аудит отбора событий и пар E05 без подгонки моделей."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import comb, prod
from pathlib import Path

TYPES = (
    ((1, 2, 3), (1, 4, 5), (2, 4, 6), (3, 5, 6)),
    ((1, 2, 4), (1, 3, 5), (2, 3, 6), (4, 5, 6)),
)
WINDOWS = (1, 2, 4, 8)
RETENTION = tuple(map(Fraction, ("0", "1/10", "1/4", "1/2", "3/4", "9/10", "1")))


def pair_counts(triples, multiplicities):
    counts = Counter()
    for triple, count in zip(triples, multiplicities, strict=True):
        counts.update({pair: count for pair in combinations(triple, 2)})
    return counts


def binomial(trials, q):
    return [comb(trials, hits) * q ** hits * (1 - q) ** (trials - hits)
            for hits in range(trials + 1)]


def event_projection(triples, pairs, probabilities):
    result = Counter()
    for multiplicities in product(range(len(probabilities)), repeat=len(triples)):
        mass = prod(probabilities[count] for count in multiplicities)
        if mass:
            counts = pair_counts(triples, multiplicities)
            result[tuple(counts[pair] for pair in pairs)] += mass
    if sum(result.values()) != 1:
        raise ValueError("Точный закон проекции не нормирован")
    return result


def event_outcomes(windows, q, pairs):
    probabilities = binomial(windows, q)
    left, right = (event_projection(triples, pairs, probabilities) for triples in TYPES)
    overlap = left.keys() & right.keys()
    expected = {tuple([k] * len(pairs)) for k, mass in enumerate(probabilities) if mass}
    if overlap != expected or any(left[key] != right[key] for key in overlap):
        raise ValueError("Нарушена точная структура пересечения проекций")
    ambiguous = (sum(left[key] for key in overlap) + sum(right[key] for key in overlap)) / 2
    if ambiguous != sum(mass ** 4 for mass in probabilities):
        raise ValueError("Перебор и биномиальная формула дали разные вероятности")
    accuracy = sum(max(left[key], right[key]) for key in left.keys() | right.keys()) / 2
    brier = brier_gain(
        ((left[key], right[key]) for key in left.keys() | right.keys()),
        Fraction(1, 4), Fraction(3, 4),
    )
    if accuracy != 1 - ambiguous / 2 or brier != (1 - ambiguous) / 16:
        raise ValueError("Точный риск расходится с аналитической формулой")
    return {
        "support_size_each_type": len(left),
        "common_vectors": len(overlap),
        "ambiguous_probability": str(ambiguous),
        "optimal_accuracy": str(accuracy),
        "brier_gain_independent_W": str(brier),
    }


def brier_gain(masses, p_left, p_right):
    baseline = (p_left + p_right) / 2
    gain = Fraction()
    for left, right in masses:
        if left + right:
            posterior_mean = (left * p_left + right * p_right) / (left + right)
            gain += (left + right) / 2 * (posterior_mean - baseline) ** 2
    return gain


def by_total_multiplicity(distribution):
    totals = Counter()
    for pairs, mass in distribution.items():
        total, remainder = divmod(sum(pairs), 3)
        if remainder:
            raise ValueError("Вектор пар не соответствует отбору целых тройных событий")
        totals[total] += mass
    return totals


def archival_outcomes(windows, pairs):
    low, high = Fraction(1, 4), Fraction(3, 4)
    projected = [
        event_projection(triples, pairs, binomial(windows, q))
        for q in (low, high) for triples in TYPES
    ]
    for distribution, q in zip(projected, (low, low, high, high), strict=True):
        if by_total_multiplicity(distribution) != Counter(dict(enumerate(binomial(4 * windows, q)))):
            raise ValueError("Итоговые счётчики не совпали с биномиальным законом")
    low_projection = projected[0] + projected[1]
    high_projection = projected[2] + projected[3]
    compressed = brier_gain(zip(binomial(4 * windows, low), binomial(4 * windows, high), strict=True),
                            low, high)
    full = brier_gain(((low_projection[key] / 2, high_projection[key] / 2)
                       for key in low_projection.keys() | high_projection.keys()), low, high)
    if full != compressed or not 0 < full < Fraction(1, 16):
        raise ValueError("Несовместимый риск архивного контроля")
    independent = brier_gain(zip(binomial(4 * windows, low), binomial(4 * windows, high), strict=True),
                              high, high)
    return {
        "brier_gain_observed_W": str(full),
        "brier_gain_true_W": str(independent),
        "brier_gain_within_known_access_regime": "0",
    }


def audit():
    complete = [pair_counts(triples, (1,) * len(triples)) for triples in TYPES]
    if complete[0] != complete[1] or set(complete[0].values()) != {1} or len(complete[0]) != 12:
        raise ValueError("Проверка полных парных проекций E05 не пройдена")
    pairs = sorted(complete[0])
    return {
        "experiment_id": "E05", "component": "observation_order", "evidence_level": "A",
        "event_retention": {n: {str(q): event_outcomes(n, q, pairs) for q in RETENTION}
                            for n in WINDOWS},
        "independent_pair_retention": {
            "identical_product_of_binomial_marginals": True,
            "optimal_accuracy": "1/2",
            "brier_gain_independent_W": "0",
        },
        "shared_archive_control": {n: archival_outcomes(n, pairs) for n in WINDOWS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Файл результата JSON")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(audit(), ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
