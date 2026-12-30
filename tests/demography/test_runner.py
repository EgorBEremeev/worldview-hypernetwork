from worldview.demography import runner
from worldview.demography.published import published_result


def test_reproduces_published_controls_and_keeps_discrepancies():
    result = published_result()
    assert all(check["matches_published_precision"] for check in result["checks"])
    model = result["table_3_model_checks"]
    assert len(model) == 32
    assert {row["year"] for row in model if not row["matches_published_precision"]} == {
        2000, 2010, 2050, 2200,
    }


def test_protocol_preserves_intervals_and_excludes_duplicate_or_unknown_values():
    raw = b"""year,population_people,population_lower_people,population_upper_people
0,100,,
1800,200,180,210
1810,240,,
1810,230,,
1820,,,
1900,300,,
1901,310,,
"""
    observations, exclusions = runner._read_csv(raw)
    assert [row["year"] for row in observations] == [1800, 1900]
    assert observations[0]["population_interval_people"] == [180, 210]
    assert [row["reason"] for row in exclusions] == [
        "outside_protocol_years", "duplicate_year", "duplicate_year",
        "invalid_row", "outside_protocol_years",
    ]


def test_holdout_beyond_pole_has_no_common_score():
    holdout = [
        {"year": year, "population_people": 100.0} for year in (1860, 1880, 1900)
    ]
    score = runner._evaluate(holdout, lambda year: 4.5 if year < 1890 else None)
    assert score["status"] == "incomplete"
    assert score["log_rmse"] is None
    assert [row["year"] for row in score["predictions"]] == [1860, 1880, 1900]
    assert score["predictions"][-1]["prediction_people"] is None
