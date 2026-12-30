"""Эталоны нативного разбора ORACC и явных абсолютных интервалов."""

import pytest

from worldview.harmonize.dates import absolute_interval, oracc_time


def _by_field(native):
    return {entry["field"]: entry for entry in oracc_time(native)}


def test_native_fields_preserve_presence_separately():
    fields = _by_field({
        "period": "Ur III",
        "date_of_origin": " \t",
        "dates_referenced": None,
    })
    assert list(fields) == ["period", "date_of_origin", "dates_referenced", "date_remarks"]
    assert fields["period"] == {
        "field": "period",
        "presence": "present",
        "raw": "Ur III",
        "kind": "period",
        "components": None,
        "absolute_interval": None,
    }
    assert fields["date_of_origin"]["raw"] == " \t"
    assert fields["date_of_origin"]["presence"] == "blank"
    assert fields["dates_referenced"]["presence"] == "null"
    assert fields["date_remarks"]["presence"] == "absent"
    for field in ("date_of_origin", "dates_referenced", "date_remarks"):
        assert fields[field]["kind"] == "missing"
        assert fields[field]["components"] is None
        assert fields[field]["absolute_interval"] is None


def test_invalid_native_type_is_explicit_and_raw_is_preserved():
    fields = _by_field({
        "period": 0,
        "date_of_origin": False,
        "dates_referenced": ["0000"],
        "date_remarks": {"native": None},
    })
    assert fields["period"]["raw"] == 0
    assert fields["date_of_origin"]["raw"] is False
    assert fields["dates_referenced"]["raw"] == ["0000"]
    assert fields["date_remarks"]["raw"] == {"native": None}
    assert all(field["presence"] == "present" and field["kind"] == "invalid" for field in fields.values())
    assert all(field["components"] is None and field["absolute_interval"] is None for field in fields.values())
    with pytest.raises(ValueError):
        oracc_time(None)


@pytest.mark.parametrize(("raw", "kind", "tokens", "markers", "alternatives"), [
    ("  SH44 - 00 - 00  ", "regnal_hyphen", ["SH44", "00", "00"], [False, True, True], False),
    ("SH25//SH44//IS03+ - 02 - 06", "regnal_hyphen", ["SH25//SH44//IS03+", "02", "06"],
     [False, False, False], True),
    ("Šū-Suen.08.00.0x", "regnal_dot", ["Šū-Suen", "08", "00", "0x"],
     [False, False, True, True], False),
    ("--.--.00.00", "regnal_dot", ["--", "--", "00", "00"], [True, True, True, True], False),
    ("XXXX - XX - 00", "unknown_markers", ["XXXX", "XX", "00"], [True, True, True], False),
    ("00.00.00.00", "unknown_markers", ["00", "00", "00", "00"], [True, True, True, True], False),
    ("XX", "unknown_markers", ["XX"], [True], False),
])
def test_regnal_forms_preserve_tokens_and_unknown_markers(raw, kind, tokens, markers, alternatives):
    result = _by_field({"date_of_origin": raw})["date_of_origin"]
    assert result["presence"] == "present"
    assert result["raw"] == raw
    assert result["kind"] == kind
    assert result["absolute_interval"] is None
    components = result["components"]
    assert [token["text"] for token in components["tokens"]] == tokens
    assert [token["marker"] for token in components["tokens"]] == markers
    assert components["has_alternatives"] is alternatives
    assert components["all_markers"] is all(markers)


def test_roles_and_unparsed_composite_are_preserved():
    date = "Šulgi.44.03m.25 (intercalated) =? Šulgi.45.03.25 (intercalated?)"
    fields = _by_field({
        "date_of_origin": date,
        "dates_referenced": "Amar-Suen.02.00.00",
        "date_remarks": "month uncertain",
    })
    assert fields["date_of_origin"]["kind"] == "unparsed"
    assert fields["date_of_origin"]["raw"] == date
    assert fields["date_of_origin"]["components"] is None
    assert fields["dates_referenced"]["kind"] == "regnal_dot"
    assert fields["dates_referenced"]["components"]["separator"] == "."
    assert fields["date_remarks"]["kind"] == "remark"
    assert fields["date_remarks"]["raw"] == "month uncertain"
    assert all(field["absolute_interval"] is None for field in fields.values())


def test_calendars_have_explicit_separate_origins():
    assert absolute_interval(-1, 1, calendar="historical", basis="сценарий А") == {
        "start": 0,
        "end": 1,
        "calendar": "astronomical",
        "source_calendar": "historical",
        "source_start": -1,
        "source_end": 1,
        "basis": "сценарий А",
    }
    assert absolute_interval(-2, -1, calendar="historical", basis="эталон")["start"] == -1
    zero_year = absolute_interval(0, 0, calendar="astronomical", basis="сценарий Б")
    assert zero_year["start"] == zero_year["end"] == 0
    assert absolute_interval(None, 1, calendar="historical", basis="эталон") is None
    assert absolute_interval(-1, None, calendar="astronomical", basis="эталон") is None


@pytest.mark.parametrize(("start", "end", "calendar", "basis"), [
    (0, 1, "historical", "основание"),
    (None, 0, "historical", "основание"),
    (1, -1, "historical", "основание"),
    (2, 1, "astronomical", "основание"),
    (True, 1, "historical", "основание"),
    (False, 1, "astronomical", "основание"),
    (-2.0, -1, "astronomical", "основание"),
    ("1", 1, "astronomical", "основание"),
    (None, None, None, "основание"),
    (1, 2, "gregorian", "основание"),
    (1, 2, "historical", None),
    (1, 2, "historical", "   "),
])
def test_invalid_absolute_interval(start, end, calendar, basis):
    with pytest.raises(ValueError):
        absolute_interval(start, end, calendar=calendar, basis=basis)
