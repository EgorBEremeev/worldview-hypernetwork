from copy import deepcopy

import pytest

from worldview.harmonize.crosswalk import build_crosswalk, find_candidates


def _uri(place_id):
    return f"https://pleiades.stoa.org/places/{place_id}"


def _places(*ids):
    return {place_id: {"place_id": place_id, "uri": _uri(place_id)} for place_id in ids}


def _candidate(place_id):
    return {
        "place_id": place_id,
        "place_uri": _uri(place_id),
        "sources": [_uri(place_id), "https://example.org/corpus-record"],
        "basis": "Явное кандидaтное соответствие в синтетической проверке.",
    }


def _config(mappings=None):
    if mappings is None:
        mappings = {
            "Girsu": [_candidate("1")],
            "Lagash": [_candidate("2")],
            "Two alternatives": [_candidate("1"), _candidate("2")],
        }
    return {
        "schema_version": "1.0",
        "crosswalk_version": "1.0.0",
        "source_field": "provenience",
        "unknown_labels": ["unknown", "uncertain"],
        "unmapped_labels": ["Umma region", "Nippur Region"],
        "mappings": mappings,
    }


def test_exact_candidates_keep_distinct_place_ids_and_do_not_resolve():
    matches = build_crosswalk(_config(), _places("1", "2"))
    girsu = find_candidates({"provenience": "Girsu"}, matches)
    lagash = find_candidates({"provenience": "Lagash"}, matches)
    assert girsu["status"] == lagash["status"] == "candidate"
    assert girsu["label"] == "Girsu" and lagash["label"] == "Lagash"
    assert girsu["candidates"] == [_candidate("1")]
    assert lagash["candidates"] == [_candidate("2")]
    assert girsu["resolved_place_id"] is lagash["resolved_place_id"] is None
    assert find_candidates({"provenience": "girsu"}, matches)["status"] == "unmapped"
    assert find_candidates({"provenience": "Girsu "}, matches)["status"] == "unmapped"
    for label in ("Umma region", "Nippur Region"):
        assert find_candidates({"provenience": label}, matches)["reason"] == "explicit_unmapped_label"


def test_ambiguous_candidates_keep_evidence_and_unresolved_status():
    config = _config()
    copy = deepcopy(config)
    matches = build_crosswalk(config, _places("1", "2"))
    result = find_candidates({"provenience": "Two alternatives"}, matches)
    assert result["status"] == "ambiguous"
    assert result["resolved_place_id"] is None
    assert result["candidates"] == [_candidate("1"), _candidate("2")]
    result["candidates"][0]["sources"].clear()
    assert find_candidates({"provenience": "Two alternatives"}, matches)["candidates"][0]["sources"]
    assert config == copy


@pytest.mark.parametrize(("native", "presence", "reason"), [
    ({}, "absent", "absent"),
    ({"provenience": None}, "null", "null"),
    ({"provenience": " "}, "blank", "blank"),
    ({"provenience": 3}, "invalid", "invalid_label_type"),
    ({"provenience": "unknown"}, "present", "native_unknown_label"),
    ({"provenience": "uncertain"}, "present", "native_unknown_label"),
])
def test_preserves_missing_and_explicit_native_uncertainty(native, presence, reason):
    matches = build_crosswalk(_config(), _places("1", "2"))
    assert find_candidates(native, matches) == {
        "label": native.get("provenience"),
        "presence": presence,
        "reason": reason,
        "status": "unknown",
        "candidates": [],
        "resolved_place_id": None,
    }


def test_unlisted_label_distinguished_from_explicitly_unmapped_region():
    matches = build_crosswalk(_config(), _places("1", "2"))
    result = find_candidates({"provenience": "Unlisted"}, matches)
    assert result["status"] == "unmapped"
    assert result["reason"] == "label_not_listed"
    assert result["label"] == "Unlisted"
    assert result["candidates"] == []


@pytest.mark.parametrize(("place", "diagnostic"), [
    ({"place_id": "2", "uri": _uri("1")}, "нативный ID"),
    ({"place_id": "1", "uri": _uri("2")}, "Place ID и URI"),
    ({"place_id": "1", "uri": "http://pleiades.stoa.org/places/1"}, "расходятся со снимком"),
])
def test_conflicting_native_place_ids_or_uris_are_rejected(place, diagnostic):
    config = _config({"Girsu": [_candidate("1")]})
    with pytest.raises(ValueError, match=diagnostic):
        build_crosswalk(config, {"1": place})


def test_candidate_without_input_place_is_rejected():
    with pytest.raises(ValueError, match="расходятся со снимком"):
        build_crosswalk(_config({"Girsu": [_candidate("1")]}), _places("2"))


def test_duplicate_candidate_and_conflicting_label_categories_are_rejected():
    places = _places("1")
    with pytest.raises(ValueError, match="повтор кандидата"):
        build_crosswalk(_config({"Girsu": [_candidate("1"), _candidate("1")]}), places)
    with pytest.raises(ValueError, match="нескольких категориях"):
        build_crosswalk(_config({"unknown": [_candidate("1")]}), places)


def test_basis_and_sources_are_required():
    config = _config({"Girsu": [_candidate("1")]})
    config["mappings"]["Girsu"][0]["basis"] = " "
    with pytest.raises(ValueError, match="основание и HTTPS-источники"):
        build_crosswalk(config, _places("1"))
    config["mappings"]["Girsu"][0] = {**_candidate("1"), "sources": ["https://example.org/no-place"]}
    with pytest.raises(ValueError, match="URI Place"):
        build_crosswalk(config, _places("1"))
