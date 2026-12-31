from fractions import Fraction

from tools.audit_e09_settlement_grid import (
    Location,
    _grid,
    _lift_counter,
    _nominal_cell,
    _phase_locations,
    _possible_cells,
)


def test_exact_a_has_one_half_open_cell_even_on_a_corner():
    assert _nominal_cell(0, 25000, 25000, (0, 0)) == (0, 1)
    assert _possible_cells(0, 25000, 0, 25000, (0, 0)) == {(0, 1)}
    assert _possible_cells(12500, 12500, 0, 25000, (12500, 12500)) == {(0, 0)}
    assert _possible_cells(-25000, 0, 0, 25000, (0, 0)) == {(-1, 0)}


def test_positive_radii_keep_exact_edge_and_corner_tangencies_only():
    origin, side = (0, 0), 25000
    assert _possible_cells(1000, 12000, 1000, side, origin) == {(-1, 0), (0, 0)}
    assert _possible_cells(24000, 12000, 1000, side, origin) == {(0, 0), (1, 0)}
    assert _possible_cells(3000, 12000, 3000, side, origin) == {(-1, 0), (0, 0)}

    expected = {(-1, -1), (-1, 0), (0, -1), (0, 0)}
    assert _possible_cells(-3000, -4000, 5000, side, origin) == expected
    just_outside = Fraction(-3000) - Fraction(1, 10**15)
    assert _possible_cells(just_outside, -4000, 5000, side, origin) == expected - {(0, 0)}


def test_bounds_count_only_fixed_cells_below_and_cap_disk_union_above():
    locations = [
        Location(Fraction(0), Fraction(12500), "A"),
        Location(Fraction(24000), Fraction(12500), "B"),
        Location(Fraction(24000), Fraction(12500), "B"),
    ]
    nominal, result = _grid(locations, 25000, (0, 0))
    assert nominal == {(0, 0): 3}
    assert result["occupied_cells_lower_bound"] == 1
    assert result["occupied_cells_upper_bound"] == 2
    assert result["unambiguous_site_ids"] == 1
    assert result["ambiguous_site_ids"] == 2
    assert result["by_quality"]["B"] == {"sites": 2, "ambiguous": 2, "ambiguous_share": 1.0}
    assert result["by_quality"]["C"]["ambiguous_share"] is None

    only_ambiguous = [Location(Fraction(25000), Fraction(25000), "D")]
    _, result = _grid(only_ambiguous, 25000, (0, 0))
    assert result["possible_union_cells"] == 4
    assert result["occupied_cells_lower_bound"] == 0
    assert result["occupied_cells_upper_bound"] == 1


def test_repeated_key_recognizes_exact_numeric_equivalence_and_keeps_conflicts():
    def row(key, x, quality):
        return {"SiteID": key, "Easting": x, "Northing": "3", "LocQual": quality}

    _, resolved, counts = _phase_locations([
        row("same", "1.0", "A"), row("same", "1.00", "A"),
        row("different", "1", "A"), row("different", "1", "B"),
        row("mixed", "1", "A"), row("mixed", "", "A"),
        row("unknown", "NaN", "C"), row("other_quality", "1", "Q"), row("", "1", "A"),
    ])
    assert set(resolved) == {"same"}
    assert counts["rows_without_site_id"] == 1
    assert counts["distinct_site_phase_keys"] == 5
    assert counts["duplicate_site_phase_keys"] == 3
    assert counts["identical_triplet_rows_collapsed"] == 1
    assert counts["conflicting_site_phase_keys"] == 2
    assert counts["single_unrecognized_triplet_keys"] == 2
    assert counts["pairs_with_unrecognized_triplets"] == 3


def test_nested_origin_lift_preserves_every_nominal_cell_counter():
    locations = [Location(Fraction(value), Fraction(value), "A") for value in (12499, 12500, 62499, 62500, 62500)]
    for origin in ((0, 0), (12500, 12500)):
        fine, _ = _grid(locations, 25000, origin)
        for side in (50000, 100000, 200000):
            direct, _ = _grid(locations, side, origin)
            assert direct == _lift_counter(fine, side // 25000)
            assert direct.total() == len(locations)
