from collections import Counter
from random import Random

import pytest


def test_e03_complete_analytic_budget_and_boundaries():
    from worldview.simulate.e03 import full_pair_metrics

    full = full_pair_metrics(4, 0.5, q=2, contact_budget=None, kstar=1)
    assert full["potential_pairs"] == full["eligible_pairs"] == full["active_pairs"] == 6
    assert full["j"] == 8
    assert full["j_per_person"] == 2
    assert full["cross_share"] == 0.5
    assert full["mean_degree"] == 3
    assert full["clock_rate"] == 4

    capped = full_pair_metrics(4, 0.5, q=2, contact_budget=3, kstar=1)
    assert capped["j"] == 6
    assert capped["j_per_person"] == 1.5
    assert capped["maximum_participation_rate"] == 3
    assert capped["cross_share"] == 0.5
    assert capped["clock_rate"] == 3

    isolated = full_pair_metrics(4, 0, q=2, contact_budget=None, kstar=1)
    assert isolated["potential_pairs"] == isolated["eligible_pairs"] == 6
    assert isolated["active_pairs"] == 2
    assert isolated["mean_degree"] == 1
    assert isolated["j"] == 4
    assert isolated["cross_share"] == 0


def test_e03_nonuniform_budget_caps_all_participations():
    from worldview.simulate.e03 import summarize_pair_rates

    metrics = summarize_pair_rates(
        4, [(0, 1, 4), (0, 2, 2), (1, 2, 1)], contact_budget=3, kstar=1
    )
    assert metrics["j"] == pytest.approx(3.6)
    assert metrics["cross_share"] == pytest.approx(4 / 9)
    assert metrics["maximum_participation_rate"] == 3
    assert metrics["mean_degree"] == 1.5


def test_e03_small_topologies_and_repeatability():
    from worldview.simulate.e03 import block_edges, degree_limited_edges, spatial_edges

    assert set(degree_limited_edges(4, [1])) == {(0, 1), (0, 2), (1, 3), (2, 3)}
    assert set(spatial_edges([(0, 0), (1, 0), (2, 0), (0, 2)], 1)) == {(0, 1), (1, 2)}
    assert not list(block_edges(6, 0, Random(111)))
    assert len(set(block_edges(6, 1, Random(111)))) == 15
    a = list(block_edges(20, 0.25, Random(111)))
    assert a == list(block_edges(20, 0.25, Random(111)))
    assert all(0 <= i < j < 20 for i, j in a)
    assert len(a) == len(set(a))


def test_e04_fixed_contacts_and_margins_with_distinct_mixing():
    from worldview.simulate.e04 import contact_edges, cross_contact_count

    edges = set(contact_edges(6, [1]))
    assert edges == {(0, 1), (0, 5), (1, 2), (2, 3), (3, 4), (4, 5)}
    assortative = [0, 0, 0, 1, 1, 1]
    disassortative = [0, 1, 0, 1, 0, 1]
    assert Counter(assortative) == Counter(disassortative) == {0: 3, 1: 3}
    assert cross_contact_count(edges, assortative) == 2
    assert cross_contact_count(edges, disassortative) == 6


def test_e04_constructive_mixing_preserves_quota_and_degree():
    from worldview.simulate.e04 import contact_edges, cross_contact_count, role_assignment

    edges = list(contact_edges(168, [1, 2, 3]))
    assert len(edges) == 504
    assert Counter(vertex for edge in edges for vertex in edge) == dict.fromkeys(range(168), 6)
    counts = [126] + [6] * 7
    expected = {"assortative": 48, "disassortative": 252}
    for mixing in ("assortative", "independent", "disassortative"):
        roles = role_assignment(counts, mixing, Random(11), Random(21), minority_stride=4)
        assert Counter(roles) == dict(enumerate(counts))
        if mixing in expected:
            assert cross_contact_count(edges, roles) == expected[mixing]


@pytest.mark.parametrize(
    ("established", "repeats", "expected"),
    [
        (False, (True, True, True), False),
        (True, (True, False, False), False),
        (True, (True, False, True), True),
        (True, (True, True, True), True),
    ],
)
def test_stability_uses_establishment_and_repeat_observations(established, repeats, expected):
    from worldview.simulate.common import is_stable

    assert is_stable(established, repeats, minimum_matches=2) is expected


def test_e05_pair_marginals_multiplicities_and_extra_predictor():
    from worldview.simulate.e05 import event_marginals, history_features, relabel_histories

    fixture = {
        "A": [(1, 2, 3), (1, 4, 5), (2, 4, 6), (3, 5, 6)],
        "B": [(1, 2, 4), (1, 3, 5), (2, 3, 6), (4, 5, 6)],
    }
    ids = [105, 120, 115, 103, 140, 123]
    a, b = relabel_histories(fixture, ids)
    assert set(a).isdisjoint(b)
    degrees, pairs = event_marginals(a)
    assert degrees == dict.fromkeys(ids, 2)
    assert len(pairs) == 12 and set(pairs.values()) == {1}
    assert (degrees, pairs) == event_marginals(b)

    repeated_degrees, repeated_pairs = event_marginals(a + a)
    assert repeated_degrees == dict.fromkeys(ids, 4)
    assert repeated_pairs == dict.fromkeys(pairs, 2)
    target_pair = ids[:2]
    neutral_pair = ids[3:5]
    target_triple = ids[:3]
    assert history_features(a, [target_pair], target_pair, target_triple) == (1, 1)
    assert history_features(b, [target_pair], target_pair, target_triple) == (1, 0)
    assert history_features(a, [neutral_pair], target_pair, target_triple) == (0, 1)
    assert history_features(b, [neutral_pair], target_pair, target_triple) == (0, 0)
