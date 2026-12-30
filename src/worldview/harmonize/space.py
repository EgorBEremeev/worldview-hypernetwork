"""Пространственные свидетельства Pleiades и структурная проверка GeoJSON."""

from copy import deepcopy
from math import isfinite
import re
from urllib.parse import urlsplit


CRS84 = "urn:ogc:def:crs:OGC::CRS84"
_PLACE_ID = re.compile(r"[0-9]+")
_CRS84_NAMES = {
    CRS84,
    "urn:ogc:def:crs:OGC:1.3:CRS84",
    "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
    "https://www.opengis.net/def/crs/OGC/1.3/CRS84",
    "OGC:CRS84",
}


def _pleiades_path(uri):
    if not isinstance(uri, str) or not uri or any(ord(char) <= 32 for char in uri):
        return None
    try:
        parsed = urlsplit(uri)
    except ValueError:
        return None
    if (
        parsed.scheme not in {"https", "http"}
        or parsed.netloc != "pleiades.stoa.org"
        or parsed.query or parsed.fragment
    ):
        return None
    parts = parsed.path.removesuffix("/").split("/")
    if len(parts) not in (3, 4) or parts[:2] != ["", "places"] or not _PLACE_ID.fullmatch(parts[2]):
        return None
    if len(parts) == 4 and (not parts[3] or parts[3] in {".", ".."}):
        return None
    return tuple(parts[2:])


def _place_identity(place_id, uri):
    """Проверить идентификатор Place и его канонический ресурс."""
    if not isinstance(place_id, str) or _pleiades_path(uri) != (place_id,):
        raise ValueError(f"Pleiades: конфликт Place ID и URI: {place_id!r}, {uri!r}")


def _number(value):
    return type(value) is int or (type(value) is float and isfinite(value))


def _position_status(value):
    if value is None or value == []:
        return "unknown"
    if not isinstance(value, list):
        return "invalid"
    if len(value) < 2:
        return "incomplete"
    if len(value) > 3 or not all(_number(element) for element in value):
        return "invalid"
    lon, lat = value[:2]
    return "valid" if -180 <= lon <= 180 and -90 <= lat <= 90 else "invalid"


def _known_crs(value):
    if value is None:
        return True
    if isinstance(value, dict) and value.get("type") == "name":
        properties = value.get("properties")
        value = properties.get("name") if isinstance(properties, dict) else None
    return isinstance(value, str) and value in _CRS84_NAMES


def _line_status(value, minimum):
    if not isinstance(value, list):
        return "invalid"
    if len(value) < minimum:
        return "incomplete"
    statuses = [_position_status(position) for position in value]
    if "invalid" in statuses:
        return "invalid"
    return "valid" if all(status == "valid" for status in statuses) else "incomplete"


def _polygon_status(rings):
    if not isinstance(rings, list):
        return "invalid"
    result = "valid"
    for ring in rings:
        status = _line_status(ring, 4)
        if status == "invalid" or (status == "valid" and ring[0] != ring[-1]):
            return "invalid"
        if status != "valid":
            result = "incomplete"
    return result


def _geometry_status(geometry, crs_supported):
    if geometry is None:
        return "unknown", None
    if not isinstance(geometry, dict):
        return "invalid", "invalid_geometry_object"
    geometry_type = geometry.get("type")
    coordinates = geometry.get("coordinates")
    if geometry_type is None:
        return "incomplete", "missing_geometry_type"
    if not isinstance(geometry_type, str):
        return "invalid", "invalid_geometry_type"
    if not crs_supported or not _known_crs(geometry.get("crs")):
        return "unsupported", "unsupported_crs"
    if geometry_type not in {"Point", "LineString", "Polygon"}:
        return "unsupported", "unsupported_geometry_type"
    if "coordinates" not in geometry:
        return "incomplete", "missing_geometry_coordinates"
    if coordinates is None or coordinates == []:
        return "unknown", None
    if geometry_type == "Point":
        status = _position_status(coordinates)
    elif geometry_type == "LineString":
        status = _line_status(coordinates, 2)
    else:
        status = _polygon_status(coordinates)
    return status, f"{status}_geometry_coordinates" if status != "valid" else None


def _issue(issues, locator, reason):
    issues.append({"record_locator": locator, "reason": reason})


def _check_resource(item, place_id, locator, seen_ids, issues):
    resource_id = item.get("id")
    uri = item.get("uri")
    if not isinstance(resource_id, str) or not resource_id:
        _issue(issues, f"{locator}/id", "missing_or_invalid_resource_id")
    else:
        if resource_id in seen_ids:
            _issue(issues, f"{locator}/id", "duplicate_resource_id")
        seen_ids.add(resource_id)
        if _pleiades_path(uri) != (place_id, resource_id):
            _issue(issues, f"{locator}/uri", "resource_uri_conflict")
    attestations = item.get("attestations")
    if isinstance(attestations, list):
        for index, attestation in enumerate(attestations):
            if not isinstance(attestation, dict):
                _issue(issues, f"{locator}/attestations/{index}", "invalid_attestation")
    elif attestations is not None:
        _issue(issues, f"{locator}/attestations", "invalid_attestations")


def _resources(native, field, place_id, crs_supported, seen_ids, issues):
    items = native.get(field)
    if items is None:
        return []
    if not isinstance(items, list):
        _issue(issues, f"/{field}", "invalid_resource_list")
        return []
    result = []
    for index, item in enumerate(items):
        locator = f"/{field}/{index}"
        if not isinstance(item, dict):
            _issue(issues, locator, "invalid_resource")
            result.append({"record_locator": locator, "raw": deepcopy(item)})
            continue
        _check_resource(item, place_id, locator, seen_ids, issues)
        result_item = deepcopy(item)
        result_item["record_locator"] = locator
        if field == "locations":
            geometry = item.get("geometry")
            status, reason = _geometry_status(
                geometry, crs_supported and _known_crs(item.get("crs"))
            )
            if reason:
                _issue(issues, f"{locator}/geometry", reason)
            result_item["geometry_status"] = status
            result_item["geometry_crs"] = CRS84 if status == "valid" else None
            result_item["geometry_dimension"] = (
                {"Point": 0, "LineString": 1, "Polygon": 2}[geometry["type"]]
                if status == "valid" else None
            )
            # Достоверность положения берётся из отдельной оценки издателя.
            accuracy = item.get("accuracy_value")
            result_item["accuracy_status"] = (
                "reported" if _number(accuracy) and accuracy >= 0 else "unknown"
            )
        result.append(result_item)
    return result


def place_support(native: dict) -> dict:
    """Сохранить представительную позицию, локации и имена без их слияния."""
    if not isinstance(native, dict):
        raise ValueError("Pleiades: ожидается объект Place")
    place_id = native.get("id")
    uri = native.get("uri")
    _place_identity(place_id, uri)

    issues = []
    crs_supported = _known_crs(native.get("crs"))
    if not crs_supported:
        _issue(issues, "/crs", "unsupported_crs")
    representative = native.get("reprPoint")
    status = _position_status(representative)
    if status in {"invalid", "incomplete"}:
        _issue(issues, "/reprPoint", f"{status}_representative_position")
    if status == "valid" and not crs_supported:
        status = "unsupported"

    seen_ids = set()
    return {
        "place_id": place_id,
        "uri": uri,
        "representative_position": deepcopy(representative),
        "representative_position_status": status,
        "representative_position_crs": CRS84 if status == "valid" else None,
        "locations": _resources(native, "locations", place_id, crs_supported, seen_ids, issues),
        "names": _resources(native, "names", place_id, crs_supported, seen_ids, issues),
        "issues": issues,
    }
