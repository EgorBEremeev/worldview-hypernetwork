"""Audit known spatial and bibliographic dependence in the South Levant survey data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

if __package__:
    from .audit_e09_settlement_grid import PERIODS, _SIZES, _location, verify_raw
else:
    from audit_e09_settlement_grid import PERIODS, _SIZES, _location, verify_raw


_CSV_REQUIRED = {"SiteID", "Period", "Easting", "Northing", "LocQual", "Source", "AltSource"}
_POINT_LAYER = "archaeo_sites"
_SURVEY_LAYER = "archaeo_survey_areas"
_SRS_ID = 32636
_ORIGINS = ("base", "half_x", "half_y", "half_xy")
_INTEGER_TEXT = re.compile(r"(?:0|-[1-9][0-9]*|[1-9][0-9]*)\Z")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _file_manifest(manifest: dict) -> dict[str, dict]:
    return {Path(item["path"]).name: item for item in manifest["files"]}


def _verified_inputs(repo_root: Path, raw_dir: Path) -> tuple[bytes, bytes, Path, dict]:
    e10 = _read_manifest(repo_root / "data/manifests/E10-south-levant-2025.json")
    e09 = _read_manifest(repo_root / "data/manifests/E09-south-levant-survey-footprints.json")
    csv_bytes, txt_bytes = verify_raw(raw_dir)
    expected_e10 = _file_manifest(e10)
    for name, content in (("archaeo_sites.csv", csv_bytes), ("archaeo_sites.txt", txt_bytes)):
        entry = expected_e10[name]
        if len(content) != entry["size_bytes"] or hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise ValueError(f"{name}: manifest checksum mismatch")

    gpkg_path = raw_dir / "dataset.gpkg"
    gpkg_entry = _file_manifest(e09)[gpkg_path.name]
    if gpkg_path.stat().st_size != gpkg_entry["size_bytes"] or _sha256(gpkg_path) != gpkg_entry["sha256"]:
        raise ValueError("dataset.gpkg: manifest checksum mismatch")
    return csv_bytes, txt_bytes, gpkg_path, {"e10": e10, "e09": e09}


def _csv_site_id(value: str) -> int:
    if not isinstance(value, str) or not _INTEGER_TEXT.fullmatch(value):
        raise ValueError("CSV SiteID is not canonical integer text")
    return int(value)


def _read_csv(csv_bytes: bytes) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig", errors="strict"), newline=""), strict=True)
    fields = reader.fieldnames or []
    if len(fields) != len(set(fields)) or not _CSV_REQUIRED.issubset(fields):
        raise ValueError("CSV has duplicate or missing required fields")
    rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("CSV row width differs from header")
    return rows


def _csv_key_audit(rows: list[dict[str, str]], gpkg_path: Path) -> dict:
    csv_counts: Counter[tuple[int, str]] = Counter()
    rows_without_key = 0
    csv_rows_by_key: dict[tuple[int, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        raw_site_id = row.get("SiteID") or ""
        period = row.get("Period") or ""
        if not raw_site_id or not period:
            rows_without_key += 1
            continue
        key = (_csv_site_id(raw_site_id), period)
        csv_counts[key] += 1
        csv_rows_by_key[key].append(row)

    connection = _open_readonly(gpkg_path)
    try:
        point_columns = _table_columns(connection, _POINT_LAYER)
        if not {"SiteID", "Period"}.issubset(point_columns):
            raise ValueError("point layer lacks SiteID or Period")
        point_rows = connection.execute(
            f'SELECT "SiteID", "Period" FROM "{_POINT_LAYER}"'
        ).fetchall()
    finally:
        connection.close()

    point_counts: Counter[tuple[int, str]] = Counter()
    for site_id, period in point_rows:
        if not isinstance(site_id, int) or isinstance(site_id, bool) or not isinstance(period, str):
            raise ValueError("point key uses an unexpected native type")
        if period:
            point_counts[(site_id, period)] += 1

    csv_keys, point_keys = set(csv_counts), set(point_counts)
    by_period = []
    for phase in PERIODS:
        csv_phase = {key for key in csv_keys if key[1] == phase}
        point_phase = {key for key in point_keys if key[1] == phase}
        by_period.append({
            "period": phase,
            "csv_unique_keys": len(csv_phase),
            "point_unique_keys": len(point_phase),
            "matched_keys": len(csv_phase & point_phase),
            "csv_only_keys": len(csv_phase - point_phase),
            "point_only_keys": len(point_phase - csv_phase),
        })

    return {
        "site_id_comparison": "CSV canonical decimal integer text parsed as an integer; GeoPackage INTEGER preserved; Period compared as exact text",
        "csv_rows": len(rows),
        "csv_rows_without_complete_key": rows_without_key,
        "csv_unique_site_phase_keys": len(csv_keys),
        "csv_duplicate_site_phase_keys": sum(count > 1 for count in csv_counts.values()),
        "csv_extra_rows_in_duplicate_keys": sum(count - 1 for count in csv_counts.values() if count > 1),
        "point_rows": len(point_rows),
        "point_unique_site_phase_keys": len(point_keys),
        "point_duplicate_site_phase_keys": sum(count > 1 for count in point_counts.values()),
        "point_extra_rows_in_duplicate_keys": sum(count - 1 for count in point_counts.values() if count > 1),
        "matched_keys": len(csv_keys & point_keys),
        "csv_only_keys": len(csv_keys - point_keys),
        "point_only_keys": len(point_keys - csv_keys),
        "target_periods": by_period,
        "_csv_rows_by_key": csv_rows_by_key,
    }


def _open_readonly(path: Path) -> sqlite3.Connection:
    uri = "file:" + quote(str(path.resolve()).replace("\\", "/"), safe="/:") + "?mode=ro&immutable=1"
    return sqlite3.connect(uri, uri=True)


def _table_columns(connection: sqlite3.Connection, table: str) -> dict[str, str]:
    escaped = table.replace('"', '""')
    return {row[1]: row[2] for row in connection.execute(f'PRAGMA table_info("{escaped}")')}


def _gpkg_audit(path: Path) -> dict:
    connection = _open_readonly(path)
    try:
        integrity = [row[0] for row in connection.execute("PRAGMA integrity_check")]
        if integrity != ["ok"]:
            raise ValueError("GeoPackage integrity check failed")

        content_rows = connection.execute(
            "SELECT table_name, data_type, srs_id FROM gpkg_contents "
            "WHERE table_name IN (?, ?) ORDER BY table_name",
            (_POINT_LAYER, _SURVEY_LAYER),
        ).fetchall()
        contents = {row[0]: {"data_type": row[1], "srs_id": row[2]} for row in content_rows}
        geometry_rows = connection.execute(
            "SELECT table_name, column_name, geometry_type_name, srs_id, z, m "
            "FROM gpkg_geometry_columns WHERE table_name IN (?, ?) ORDER BY table_name",
            (_POINT_LAYER, _SURVEY_LAYER),
        ).fetchall()
        geometry = {
            row[0]: {"column": row[1], "type": row[2], "srs_id": row[3], "z": row[4], "m": row[5]}
            for row in geometry_rows
        }
        if set(contents) != {_POINT_LAYER, _SURVEY_LAYER} or set(geometry) != {_POINT_LAYER, _SURVEY_LAYER}:
            raise ValueError("expected GeoPackage feature layers are absent")
        if any(contents[layer]["data_type"] != "features" or contents[layer]["srs_id"] != _SRS_ID for layer in contents):
            raise ValueError("unexpected GeoPackage layer type or CRS")
        expected_geometry = {_POINT_LAYER: "POINT", _SURVEY_LAYER: "POLYGON"}
        if any(geometry[layer]["type"] != kind or geometry[layer]["srs_id"] != _SRS_ID
               for layer, kind in expected_geometry.items()):
            raise ValueError("unexpected geometry metadata")
        epsg_row = connection.execute(
            "SELECT organization, organization_coordsys_id FROM gpkg_spatial_ref_sys WHERE srs_id = ?",
            (_SRS_ID,),
        ).fetchone()
        if epsg_row != ("EPSG", _SRS_ID):
            raise ValueError("EPSG:32636 declaration missing from spatial reference table")

        survey_columns = _table_columns(connection, _SURVEY_LAYER)
        attribute_names = [name for name in survey_columns if name not in {"fid", "geom"}]
        if not attribute_names:
            raise ValueError("survey polygon layer has no nongeometry attributes")
        quoted = ", ".join('"' + name.replace('"', '""') + '"' for name in attribute_names)
        polygon_rows = connection.execute(f'SELECT {quoted} FROM "{_SURVEY_LAYER}"').fetchall()
        field_completeness = []
        for index, name in enumerate(attribute_names):
            missing = sum(
                value is None or (isinstance(value, str) and not value.strip())
                for value in (row[index] for row in polygon_rows)
            )
            field_completeness.append({
                "attribute": name,
                "present_features": len(polygon_rows) - missing,
                "missing_or_blank_features": missing,
            })
        rows_with_any_missing = sum(any(
            value is None or (isinstance(value, str) and not value.strip()) for value in row
        ) for row in polygon_rows)
        return {
            "integrity_check": "ok",
            "point_layer": {
                "name": _POINT_LAYER,
                "geometry_type": geometry[_POINT_LAYER]["type"],
                "srs_id": geometry[_POINT_LAYER]["srs_id"],
                "declared_site_id_type": _table_columns(connection, _POINT_LAYER).get("SiteID"),
                "feature_rows": connection.execute(f'SELECT count(*) FROM "{_POINT_LAYER}"').fetchone()[0],
            },
            "survey_polygon_layer": {
                "name": _SURVEY_LAYER,
                "publication_layer_name": "archaeo_surveys_area",
                "geometry_type": geometry[_SURVEY_LAYER]["type"],
                "srs_id": geometry[_SURVEY_LAYER]["srs_id"],
                "feature_rows": len(polygon_rows),
                "nongeometry_attribute_count": len(attribute_names),
                "features_with_any_missing_or_blank_attribute": rows_with_any_missing,
                "features_with_all_attributes_present": len(polygon_rows) - rows_with_any_missing,
                "field_completeness": field_completeness,
            },
            "geometry_membership_checked": False,
            "geometry_membership_note": "Feature geometries were not decoded; no polygon containment or overlap result is reported.",
        }
    finally:
        connection.close()


def _source_labels(rows_by_key: dict[tuple[int, str], list[dict[str, str]]]) -> tuple[dict, dict]:
    labels_by_key: dict[tuple[int, str], set[str]] = {}
    field_rows = Counter()
    for key, rows in rows_by_key.items():
        labels: set[str] = set()
        for row in rows:
            for field in ("Source", "AltSource"):
                value = row.get(field) or ""
                value = value.strip()
                if value:
                    labels.add(value)
                    field_rows[field] += 1
        labels_by_key[key] = labels
    summary = {
        "fields_used": ["Source", "AltSource"],
        "site_phase_keys_with_any_known_label": sum(bool(labels) for labels in labels_by_key.values()),
        "site_phase_keys_without_known_label": sum(not labels for labels in labels_by_key.values()),
        "distinct_literal_labels_after_outer_trim": len(set().union(*labels_by_key.values())) if labels_by_key else 0,
        "source_field_nonempty_rows": field_rows["Source"],
        "altsource_field_nonempty_rows": field_rows["AltSource"],
        "matching_rule": "Exact literal equality after trimming outer whitespace; no spelling harmonization.",
    }
    return labels_by_key, summary


class _DisjointSet:
    def __init__(self, values):
        self.parent = {value: value for value in values}
        self.size = {value: 1 for value in values}

    def find(self, value):
        while value != self.parent[value]:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, first, second):
        left, right = self.find(first), self.find(second)
        if left == right:
            return
        if self.size[left] < self.size[right]:
            left, right = right, left
        self.parent[right] = left
        self.size[left] += self.size[right]

    def component_sizes(self):
        counts = Counter(self.find(value) for value in self.parent)
        return list(counts.values())


def _component_summary(resolved_locations, labels_by_key, side: int, origin: tuple[int, int]) -> dict:
    cell_by_key = {
        key: ((location.x - origin[0]) // side, (location.y - origin[1]) // side)
        for key, location in resolved_locations.items()
    }
    nodes = set(cell_by_key.values())
    source_cells: dict[str, set] = defaultdict(set)
    site_cells: dict[object, set] = defaultdict(set)
    for key, cell in cell_by_key.items():
        site_cells[key[0]].add(cell)
        for label in labels_by_key.get(key, set()):
            source_cells[label].add(cell)

    components = _DisjointSet(nodes)
    for cell_sets in (*source_cells.values(), *site_cells.values()):
        cells = list(cell_sets)
        if cells:
            first = cells[0]
            for cell in cells[1:]:
                components.union(first, cell)
    sizes = components.component_sizes()
    return {
        "occupied_cells": len(nodes),
        "connected_components": len(sizes),
        "largest_component_cells": max(sizes, default=0),
    }


def _dependency_grid(rows_by_key, labels_by_key) -> tuple[list[dict], dict]:
    resolved_locations = {}
    resolution_summary = {}
    for key, rows in rows_by_key.items():
        distinct = {_location(row) for row in rows}
        if len(distinct) == 1 and next(iter(distinct)).recognized:
            resolved_locations[key] = next(iter(distinct))
        else:
            continue

    for phase in (*PERIODS, "all_target_periods"):
        subset = (set(rows_by_key) if phase == "all_target_periods"
                  else {key for key in rows_by_key if key[1] == phase})
        resolution_summary[phase] = {
            "site_phase_keys": len(subset),
            "resolved_site_phase_keys": sum(key in resolved_locations for key in subset),
            "unresolved_site_phase_keys": sum(key not in resolved_locations for key in subset),
        }

    results = []
    for phase in (*PERIODS, "all_target_periods"):
        subset = set(rows_by_key) if phase == "all_target_periods" else {
            key for key in rows_by_key if key[1] == phase
        }
        phase_locations = {key: value for key, value in resolved_locations.items() if key in subset}
        phase_labels = {key: labels_by_key.get(key, set()) for key in phase_locations}
        for side in _SIZES:
            origin_values = {
                "base": (0, 0),
                "half_x": (side // 2, 0),
                "half_y": (0, side // 2),
                "half_xy": (side // 2, side // 2),
            }
            for origin_name in _ORIGINS:
                counts = _component_summary(phase_locations, phase_labels, side, origin_values[origin_name])
                results.append({
                    "period_group": phase,
                    "cell_side_m": side,
                    "grid_origin": origin_name,
                    **counts,
                })
    return results, resolution_summary


def audit(repo_root: Path, raw_dir: Path) -> dict:
    csv_bytes, txt_bytes, gpkg_path, manifests = _verified_inputs(repo_root, raw_dir)
    rows = _read_csv(csv_bytes)
    csv_key_audit = _csv_key_audit(rows, gpkg_path)
    rows_by_key = {
        key: value for key, value in csv_key_audit.pop("_csv_rows_by_key").items()
        if key[1] in PERIODS
    }
    labels_by_key, label_summary = _source_labels(rows_by_key)
    component_results, resolution_summary = _dependency_grid(rows_by_key, labels_by_key)
    gpkg_summary = _gpkg_audit(gpkg_path)
    if not txt_bytes:
        raise ValueError("text documentation file is empty")

    return {
        "audit": "E09-south-levant-survey-dependence",
        "evidence_level": "readiness audit; not an H08 test",
        "source": {
            "canonical_source_id": manifests["e09"].get("canonical_source"),
            "release_id": manifests["e09"].get("release_id"),
            "release_url": manifests["e09"].get("release_url"),
            "article_url": manifests["e10"].get("article_url"),
            "license": manifests["e09"].get("license"),
            "license_url": manifests["e09"].get("license_url"),
        },
        "input_sha256": {
            "archaeo_sites.csv": hashlib.sha256(csv_bytes).hexdigest(),
            "archaeo_sites.txt": hashlib.sha256(txt_bytes).hexdigest(),
            "dataset.gpkg": _sha256(gpkg_path),
            "e10_manifest": _sha256(repo_root / "data/manifests/E10-south-levant-2025.json"),
            "e09_manifest": _sha256(repo_root / "data/manifests/E09-south-levant-survey-footprints.json"),
        },
        "csv_gpkg_key_comparison": csv_key_audit,
        "geopackage": gpkg_summary,
        "source_label_summary": label_summary,
        "location_resolution": resolution_summary,
        "dependency_components": component_results,
        "interpretation_limits": [
            "A component joins only cells connected by exact known Source/AltSource labels or a repeated exact SiteID.",
            "Separate components are not evidence of independence; unrecorded aliases and bibliographic dependencies may remain.",
            "Survey polygons and site-phase counts do not measure survey completeness, exposure, N, J, W, or H08.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = audit(args.repo_root.resolve(), args.raw_dir.resolve())
        payload = (json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as output:
            output.write(payload)
    except (OSError, UnicodeError, csv.Error, sqlite3.Error, ValueError, KeyError) as error:
        parser.exit(2, f"E09: {error}\n")
    print(f"E09: output created; site-phase={result['csv_gpkg_key_comparison']['matched_keys']}; "
          f"target grid results={len(result['dependency_components'])}; "
          f"SHA-256={hashlib.sha256(payload).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
