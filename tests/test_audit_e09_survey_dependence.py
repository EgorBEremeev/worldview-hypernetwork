from fractions import Fraction

from tools.audit_e09_settlement_grid import Location
from tools.audit_e09_survey_dependence import _component_summary, _source_labels


def test_altsource_connects_cells_and_outer_whitespace_is_trimmed():
    rows_by_key = {
        (1, "Late Bronze Age II"): [
            {"Source": " main ", "AltSource": " shared alias "},
        ],
        (2, "Late Bronze Age II"): [
            {"Source": "other", "AltSource": "shared alias"},
        ],
    }
    labels, summary = _source_labels(rows_by_key)
    locations = {
        (1, "Late Bronze Age II"): Location(Fraction(1000), Fraction(1000), "A"),
        (2, "Late Bronze Age II"): Location(Fraction(51000), Fraction(1000), "A"),
    }

    result = _component_summary(locations, labels, 25000, (0, 0))

    assert summary["distinct_literal_labels_after_outer_trim"] == 3
    assert result == {"occupied_cells": 2, "connected_components": 1, "largest_component_cells": 2}


def test_transitive_alt_source_and_repeated_site_id_join_three_cells():
    rows_by_key = {
        (11, "Late Bronze Age II"): [{"Source": "", "AltSource": "bridge"}],
        (22, "Late Bronze Age II"): [{"Source": "", "AltSource": "bridge"}],
        (22, "Iron Age I"): [{"Source": "separate", "AltSource": ""}],
    }
    labels, _ = _source_labels(rows_by_key)
    locations = {
        (11, "Late Bronze Age II"): Location(Fraction(1000), Fraction(1000), "A"),
        (22, "Late Bronze Age II"): Location(Fraction(51000), Fraction(1000), "A"),
        (22, "Iron Age I"): Location(Fraction(101000), Fraction(1000), "A"),
    }

    result = _component_summary(locations, labels, 25000, (0, 0))

    assert result == {"occupied_cells": 3, "connected_components": 1, "largest_component_cells": 3}
