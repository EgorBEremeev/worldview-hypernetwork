"""Проверки сохранности альтернатив и диагностики исходной записи Pleiades."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pytest
import yaml

from worldview.ingest.pleiades import parse


ROOT = Path(__file__).resolve().parents[2]


def _place(**updates):
    return {
        "@type": "Place",
        "type": "FeatureCollection",
        "id": "42",
        "uri": "https://pleiades.stoa.org/places/42",
        "title": "Условное место",
    } | updates


@pytest.fixture
def json_path():
    with NamedTemporaryFile(suffix=".json", delete=False) as handle:
        path = Path(handle.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def _write(path, document):
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    return path


def test_native_location_and_name_attestations_remain_separate(json_path):
    document = _place(
        locations=[
            {
                "id": "mapped-site",
                "geometry": {"type": "Point", "coordinates": [12.5, 30]},
                "start": -2500,
                "end": -2000,
                "attestations": [
                    {"timePeriod": "source-specific-period", "confidence": "possible"},
                    {"timePeriod": "other-period", "confidence": None},
                ],
            },
            {
                "id": "alternative-site",
                "geometry": None,
                "start": None,
                "attestations": [{"timePeriod": None}],
            },
        ],
        names=[
            {
                "id": "name",
                "romanized": "Ü",
                "start": -2200,
                "end": -2100,
                "attestations": [{"timePeriod": "name-period", "confidence": "unknown"}],
            },
        ],
        features=[{"type": "Feature", "id": "mapped-site"}],
        history=[{"modified": "2022-01-02T03:04:05Z"}],
        reprPoint=[12.5, 30],
    )
    records, issues = parse(_write(json_path, document))
    assert issues == []
    assert records == [{"source_record_id": "42", "record_locator": "$", "native": document}]
    locations = records[0]["native"]["locations"]
    assert locations[1]["start"] is None
    assert "end" not in locations[1]
    assert len(locations[0]["attestations"]) == 2


def test_null_missing_and_empty_native_collections_are_distinct(json_path):
    records, issues = parse(_write(json_path, _place(names=None, locations=[])))
    assert issues == []
    native = records[0]["native"]
    assert native["names"] is None
    assert native["locations"] == []
    assert "history" not in native


@pytest.mark.parametrize(("updates", "locator", "reason"), [
    ({"id": 42}, "$.id", "invalid_place_id"),
    ({"id": "042"}, "$.id", "invalid_place_id"),
    ({"id": "۴۲"}, "$.id", "invalid_place_id"),
    ({"uri": "https://pleiades.stoa.org/places/41"}, "$.uri", "invalid_place_uri"),
    ({"uri": "https://elsewhere.test/places/42"}, "$.uri", "invalid_place_uri"),
    ({"uri": None}, "$.uri", "invalid_place_uri"),
])
def test_invalid_place_identity_is_a_row_error(json_path, updates, locator, reason):
    assert parse(_write(json_path, _place(**updates))) == ([], [
        {"record_locator": locator, "reason": reason},
    ])


def test_native_historical_http_uri_is_retained(json_path):
    document = _place(uri="http://pleiades.stoa.org/places/42")
    rows, issues = parse(_write(json_path, document))
    assert issues == []
    assert rows[0]["native"]["uri"] == document["uri"]


def test_malformed_nested_rows_have_stable_locators_and_keep_native(json_path):
    document = _place(
        locations=[
            "broken",
            {"id": None, "attestations": [None, {"timePeriod": "unknown"}]},
            {"id": "loc-2", "attestations": "unexpected"},
        ],
        names="unparsed-names",
    )
    rows, issues = parse(_write(json_path, document))
    assert rows[0]["native"] == document
    assert issues == [
        {"record_locator": "$.locations[0]", "reason": "invalid_nested_object"},
        {"record_locator": "$.locations[1].id", "reason": "invalid_nested_id"},
        {"record_locator": "$.locations[1].attestations[0]", "reason": "invalid_attestation"},
        {"record_locator": "$.locations[2].attestations", "reason": "invalid_attestations"},
        {"record_locator": "$.names", "reason": "invalid_collection"},
    ]


@pytest.mark.parametrize("data", [
    b"not-json",
    b"\xff",
    b"[]",
    b'{"type": "FeatureCollection", "features": []}',
    b'{"@type": "Location", "type": "FeatureCollection"}',
    b'{"@type": "Place", "type": "Other"}',
    b'{"@type":"Place","type":"FeatureCollection","id":"42","id":"43"}',
    b'{"@type":"Place","type":"FeatureCollection","reprPoint":[NaN,0]}',
    b'{"@type":"Place","type":"FeatureCollection","reprPoint":[1e999,0]}',
])
def test_unusable_document_is_a_value_error(json_path, data):
    path = json_path
    path.write_bytes(data)
    with pytest.raises(ValueError, match="Pleiades"):
        parse(path)


def test_fixed_local_snapshot():
    manifest_path = ROOT / "data/manifests/SRC-006-pleiades.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    paths = [ROOT / file["path"] for file in manifest["files"]]
    if not any(path.is_file() for path in paths):
        pytest.skip("нужны исходные локальные JSON Pleiades из манифеста SRC-006")

    expected = {
        "912985": (3, 9, 6, 31),
        "912855": (2, 4, 6, 4),
        "959120263": (2, 2, 4, 4),
        "44626252": (2, 5, 4, 8),
        "912910": (3, 14, 9, 52),
    }
    observed = {}
    for file, path in zip(manifest["files"], paths, strict=True):
        payload = path.read_bytes()
        assert len(payload) == file["file_size_bytes"]
        assert hashlib.sha256(payload).hexdigest() == file["sha256"]
        records, issues = parse(path)
        assert not issues and len(records) == 1
        record = records[0]
        native = record["native"]
        assert native == json.loads(payload)
        assert native["uri"] + "/json" == file["uri"]
        assert record["source_record_id"] == file["source_record_id"]
        assert max(entry["modified"] for entry in native["history"]) == file["latest_native_history_modified"]
        locations, names = native["locations"], native["names"]
        observed[record["source_record_id"]] = (
            len(locations),
            len(names),
            sum(len(location["attestations"]) for location in locations),
            sum(len(name["attestations"]) for name in names),
        )
    assert observed == expected
