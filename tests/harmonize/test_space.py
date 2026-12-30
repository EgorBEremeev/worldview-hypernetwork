from copy import deepcopy

import pytest

from worldview.harmonize.space import CRS84, place_support


URI = "https://pleiades.stoa.org/places/12345"


def _place(**overrides):
    return {"id": "12345", "uri": URI, **overrides}


def _location(geometry, slug="a", **overrides):
    return {
        "id": slug,
        "uri": f"{URI}/{slug}",
        "geometry": geometry,
        **overrides,
    }


def test_separate_native_location_name_attestations_and_representative_position():
    location = _location(
        {"type": "Point", "coordinates": [140, 50, 25]},
        accuracy="https://pleiades.stoa.org/features/metadata/example",
        accuracy_value=20.0,
        start=-2300,
        end=None,
        associationCertainty="less-certain",
        attestations=[{"confidence": "associated", "timePeriod": "some-period"}],
    )
    name = {
        "id": "ancient-name",
        "uri": f"{URI}/ancient-name",
        "start": -2000,
        "end": -1900,
        "associationCertaintyURI": "https://pleiades.stoa.org/vocabularies/example",
        "attestations": [{"confidence": "certain", "timePeriod": "some-other-period"}],
    }
    native = _place(reprPoint=[120, 55], locations=[location], names=[name])
    result = place_support(native)

    assert result["place_id"] == "12345" and result["uri"] == URI
    assert result["representative_position"] == [120, 55]
    assert result["representative_position_status"] == "valid"
    assert result["representative_position_crs"] == CRS84
    assert result["issues"] == []
    stored = result["locations"][0]
    assert stored["geometry"] == location["geometry"]
    assert stored["geometry_status"] == "valid"
    assert stored["geometry_crs"] == CRS84
    assert stored["geometry_dimension"] == 0
    assert stored["accuracy_status"] == "reported"
    for field in ("id", "uri", "accuracy", "accuracy_value", "start", "end", "associationCertainty", "attestations"):
        assert stored[field] == location[field]
    assert result["names"][0] == {**name, "record_locator": "/names/0"}
    stored["geometry"]["coordinates"][0] = 100
    assert native["locations"][0]["geometry"]["coordinates"][0] == 140


@pytest.mark.parametrize(("geometry", "dimension"), [
    ({"type": "LineString", "coordinates": [[141, 40], [142, 41], [143, 40]]}, 1),
    ({"type": "Polygon", "coordinates": [
        [[140, 40], [143, 40], [143, 43], [140, 40]],
    ]}, 2),
])
def test_lines_keep_order_and_polygons_keep_closed_rings(geometry, dimension):
    result = place_support(_place(locations=[_location(geometry)]))
    loc = result["locations"][0]
    assert loc["geometry"] == geometry
    assert loc["geometry_status"] == "valid"
    assert loc["geometry_dimension"] == dimension
    assert loc["accuracy_status"] == "unknown"


@pytest.mark.parametrize(("geometry", "status", "reason"), [
    (None, "unknown", None),
    ({"type": "Point", "coordinates": []}, "unknown", None),
    ({"type": "Point"}, "incomplete", "missing_geometry_coordinates"),
    ({"type": "Point", "coordinates": [30]}, "incomplete", "incomplete_geometry_coordinates"),
    ({"type": "Point", "coordinates": [31, 95]}, "invalid", "invalid_geometry_coordinates"),
    ({"type": "Point", "coordinates": [False, 50]}, "invalid", "invalid_geometry_coordinates"),
    ({"type": "Point", "coordinates": [181, 50]}, "invalid", "invalid_geometry_coordinates"),
    ({"type": "Point", "coordinates": [31, float("inf")]}, "invalid", "invalid_geometry_coordinates"),
    ({"type": "LineString", "coordinates": [[141, 40]]}, "incomplete", "incomplete_geometry_coordinates"),
    ({"type": "Polygon", "coordinates": [
        [[140, 40], [143, 40], [143, 43], [140, 43]],
    ]}, "invalid", "invalid_geometry_coordinates"),
    ({"type": "MultiPoint", "coordinates": [[140, 40]]}, "unsupported", "unsupported_geometry_type"),
])
def test_unknown_incomplete_unsupported_and_invalid_geometries_are_distinct(geometry, status, reason):
    result = place_support(_place(locations=[_location(geometry, accuracy_value=None)]))
    loc = result["locations"][0]
    assert loc["geometry"] == geometry
    assert loc["geometry_status"] == status
    assert loc["geometry_crs"] is None
    assert loc["geometry_dimension"] is None
    assert loc["accuracy_status"] == "unknown"
    expected = [{"record_locator": "/locations/0/geometry", "reason": reason}] if reason else []
    assert result["issues"] == expected


def test_projected_or_ambiguous_crs_does_not_authorize_xy_decoding():
    geometry = {"type": "Point", "coordinates": [31, 42]}
    override = {"type": "name", "properties": {"name": "EPSG:4326"}}
    native = _place(reprPoint=[31, 42], crs=override, locations=[_location(geometry)])
    result = place_support(native)
    assert result["representative_position"] == [31, 42]
    assert result["representative_position_status"] == "unsupported"
    assert result["representative_position_crs"] is None
    assert result["locations"][0]["geometry_status"] == "unsupported"
    assert result["issues"] == [
        {"record_locator": "/crs", "reason": "unsupported_crs"},
        {"record_locator": "/locations/0/geometry", "reason": "unsupported_crs"},
    ]
    native["crs"]["properties"]["name"] = CRS84
    assert place_support(native)["locations"][0]["geometry_status"] == "valid"


def test_duplicate_native_resource_ids_and_conflicting_links_are_addressed():
    native = _place(
        locations=[
            _location(None),
            _location(None, uri="https://pleiades.stoa.org/places/67890/a"),
        ],
        names=[{"id": "b", "uri": f"{URI}/b", "attestations": [None]}],
    )
    before = deepcopy(native)
    result = place_support(native)
    assert native == before
    assert len(result["locations"]) == 2
    assert result["issues"] == [
        {"record_locator": "/locations/1/id", "reason": "duplicate_resource_id"},
        {"record_locator": "/locations/1/uri", "reason": "resource_uri_conflict"},
        {"record_locator": "/names/0/attestations/0", "reason": "invalid_attestation"},
    ]
    assert result["representative_position"] is None
    assert result["representative_position_status"] == "unknown"


def test_place_id_conflicting_with_canonical_uri_is_rejected():
    with pytest.raises(ValueError, match="Place ID и URI"):
        place_support(_place(uri="https://pleiades.stoa.org/places/67890"))
