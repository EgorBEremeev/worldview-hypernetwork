from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from random import Random

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml"


def load(path):
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


def config(experiment_id):
    return load(f"configs/experiments/{experiment_id}-v1.0.0.yaml")


def protocol(experiment_id):
    return load(f"hypotheses/protocols/{experiment_id}-v1.0.0.yaml")


@pytest.mark.parametrize("experiment", ("E03", "E04", "E05", "E08"))
def test_design_traceability_and_independent_seed_ranges(experiment):
    settings = config(experiment)
    design = protocol(experiment)
    registry = load(REGISTRY)
    allowed = {
        row["id"] for row in registry["hypotheses"] if experiment in row["experiments"]
    }
    assert design["experiment_id"] == settings["experiment_id"] == experiment
    assert settings["protocol"] == f"hypotheses/protocols/{experiment}-v1.0.0.yaml"
    assert design["configuration"] == f"configs/experiments/{experiment}-v1.0.0.yaml"
    assert design["configuration_sha256"] == sha256((ROOT / design["configuration"]).read_bytes()).hexdigest()
    assert design["schema_version"] == settings["schema_version"] == "1.0"
    assert design["evidence_level"] == "B"
    assert design["status"] in {"draft", "frozen"}
    assert design["hypothesis_ids"] and set(design["hypothesis_ids"]) <= allowed
    for field in ("split", "uncertainty", "interpretation_limits"):
        assert isinstance(design[field], str) and design[field].strip()
    for field in ("exclusions", "negative_controls"):
        assert design[field] and all(isinstance(item, str) for item in design[field])

    seed_ranges = []
    for fold in ("train", "holdout"):
        start = settings["split"][fold]["first_seed"]
        count = settings["split"][fold]["count"]
        assert count >= 30
        seed_ranges.append(set(range(start, start + count)))
    train, holdout = seed_ranges
    assert train.isdisjoint(holdout)
    assert settings["uncertainty"]["bootstrap_seed"] not in train | holdout


def test_e03_e04_cover_canonical_factorial_grids():
    experiments = {row["id"]: row for row in load(REGISTRY)["experiments"]}
    e03 = config("E03")["parameters"]
    e04 = config("E04")["parameters"]
    grid03 = experiments["E03"]["synthetic_grid"]
    grid04 = experiments["E04"]["synthetic_grid"]
    assert e03["population_sizes"] == grid03["N"]
    assert e03["eta"] == grid03["eta"]
    assert e03["topologies"] == grid03["topologies"]
    assert set(e03["budgets"]) == {"unlimited", "capped"}
    assert all(e04[key] == grid04[key] for key in grid04)
    assert e04["mechanisms"] == ["null", "compatibility", "falling_compatibility"]


def test_e04_mixing_gap_on_independent_design_seeds():
    # Только ролевые перестановки. Эти seed вне train и holdout.
    population = 168
    edges = [tuple(sorted((i, (i + d) % population))) for i in range(population) for d in (1, 2, 3)]
    assert len(set(edges)) == 504

    def cross_count(roles):
        return sum(roles[i] != roles[j] for i, j in edges)

    for signatures, distribution in product((2, 4, 8), ("balanced", "imbalanced")):
        if distribution == "balanced":
            counts = [population // signatures] * signatures
            spaced = list(range(signatures)) * (population // signatures)
            high_expected = 336 if signatures == 2 else 504
        else:
            counts = [126] + [42 // (signatures - 1)] * (signatures - 1)
            minority_roles = [role for role in range(1, signatures) for _ in range(counts[role])]
            spaced = [0] * population
            spaced[::4] = minority_roles
            high_expected = 252
        contiguous = [role for role, count in enumerate(counts) for _ in range(count)]
        low = cross_count(contiguous)
        high = cross_count(spaced)
        assert Counter(contiguous) == Counter(spaced)
        assert low == 6 * signatures
        assert high == high_expected
        passes = 0
        for seed in range(917000, 917200):
            independent = contiguous.copy()
            Random(seed).shuffle(independent)
            middle = cross_count(independent)
            passes += min(middle - low, high - middle) >= 0.04 * len(edges)
        assert passes >= 180, (signatures, distribution, passes)


def test_e05_canonical_equivalence_and_common_pair_signal():
    entry = next(row for row in load(REGISTRY)["experiments"] if row["id"] == "E05")
    histories = entry["pairwise_equivalent_fixture"]
    expected = protocol("E05")["exact_fixtures"]
    signature = {tuple(sorted(event)) for event in histories["A"]}
    assert signature.isdisjoint({tuple(sorted(event)) for event in histories["B"]})
    expected_pairs = {(i, j): count for i, j, count in expected["pair_counts"]}
    for events in histories.values():
        degree = Counter(person for event in events for person in event)
        projected = Counter(pair for event in events for pair in combinations(sorted(event), 2))
        assert list(sorted(degree.values())) == expected["degrees_per_history"]
        assert projected == expected_pairs

    parameters = config("E05")["parameters"]
    target = tuple(parameters["target_triple"])
    assert target in signature
    assert target not in {tuple(sorted(event)) for event in histories["B"]}
    assert tuple(parameters["target_pair"]) != tuple(parameters["neutral_pair"])
    assert parameters["mechanisms"]["pair"]["pair_coefficient"] > 0
    assert parameters["mechanisms"]["pair"]["triple_coefficient"] == 0
    assert parameters["mechanisms"]["triple"]["triple_coefficient"] > 0
    assert parameters["mechanisms"]["independent"]["pair_coefficient"] == 0
    assert parameters["mechanisms"]["independent"]["triple_coefficient"] == 0
