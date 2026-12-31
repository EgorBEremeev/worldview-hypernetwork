"""Сверка точек и полигонов обследований в зафиксированном GeoPackage."""

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from math import floor
from pathlib import Path
from statistics import median

import shapely

if __package__:
    from .audit_e10_south_levant import PERIODS
else:
    from audit_e10_south_levant import PERIODS


_MANIFEST = Path(__file__).resolve().parents[1] / "data/manifests/E09-south-levant-survey-footprints.json"
_ENVELOPE_LENGTH = {0: 0, 1: 4, 2: 6, 3: 6, 4: 8}
_SIDES = (25000, 50000, 100000, 200000)


def _geometry(blob):
    if not blob or len(blob) < 8 or blob[:3] != b"GP\x00" or blob[3] & 0xF0:
        raise ValueError("Ожидалась непустая стандартная геометрия GeoPackage")
    code = (blob[3] >> 1) & 7
    if code not in _ENVELOPE_LENGTH:
        raise ValueError("Неизвестный тип конверта GeoPackage")
    endian = "little" if blob[3] & 1 else "big"
    if int.from_bytes(blob[4:8], endian, signed=True) != 32636:
        raise ValueError("Показатель CRS геометрии не соответствует EPSG:32636")
    return shapely.from_wkb(blob[8 + 8 * _ENVELOPE_LENGTH[code]:])


def _point_membership(points, tree):
    counts = Counter()
    for point in points:
        covering = len(tree.query(point, predicate="covered_by"))
        interior = len(tree.query(point, predicate="within"))
        counts["outside"] += covering == 0
        counts["one_polygon"] += covering == 1
        counts["multiple_polygons"] += covering > 1
        counts["polygon_boundary"] += interior < covering
    return dict(counts)


def _grid_coverage(points, footprint, side):
    cells = {(floor(point.x / side), floor(point.y / side)) for point in points}
    shares = []
    for i, j in cells:
        square = shapely.box(i * side, j * side, (i + 1) * side, (j + 1) * side)
        shares.append(shapely.intersection(square, footprint).area / (side * side))
    if not shares:
        raise ValueError("В выбранной фазе нет точек")
    return {
        "occupied": len(cells),
        "zero_polygon_area": sum(share == 0 for share in shares),
        "min_share": round(min(shares), 6),
        "median_share": round(median(shares), 6),
        "max_share": round(max(shares), 6),
    }


def _phase(db, period, tree, footprint):
    sites = {}
    discrepancy = 0.0
    statement = "SELECT SiteID, geom, Easting, Northing FROM archaeo_sites WHERE Period=? ORDER BY fid"
    for site_id, blob, easting, northing in db.execute(statement, (period,)):
        point = _geometry(blob)
        if point.geom_type != "Point" or not point.is_valid or point.is_empty or site_id is None:
            raise ValueError("Нераспознанная точка или SiteID")
        if site_id in sites and not point.equals(sites[site_id]):
            raise ValueError("Один SiteID имеет неодинаковую геометрию в фазе")
        sites[site_id] = point
        discrepancy = max(discrepancy, abs(point.x - easting), abs(point.y - northing))
    points = list(sites.values())
    return {
        "sites": len(points),
        "max_attribute_coordinate_difference_m": round(discrepancy, 8),
        "point_membership": _point_membership(points, tree),
        "occupied_cell_area_shares_by_side_m": {str(side): _grid_coverage(points, footprint, side) for side in _SIDES},
    }


def audit(path):
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha256 != manifest["files"][0]["sha256"]:
        raise ValueError("Хеш GeoPackage расходится с манифестом")
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as db:
        layers = set(db.execute("SELECT table_name, geometry_type_name, srs_id FROM gpkg_geometry_columns"))
        required = {("archaeo_sites", "POINT", 32636), ("archaeo_survey_areas", "POLYGON", 32636)}
        if not required.issubset(layers):
            raise ValueError("Типы двух слоёв или CRS не совпадают с выпуском")
        polygons = [_geometry(blob) for (blob,) in db.execute("SELECT geom FROM archaeo_survey_areas ORDER BY fid")]
        if not polygons or any(p.geom_type != "Polygon" or not p.is_valid or p.is_empty for p in polygons):
            raise ValueError("Пустой слой обследований или некорректный полигон")
        footprint = shapely.union_all(polygons)
        tree = shapely.STRtree(polygons)
        return {
            "input_sha256": sha256,
            "survey_polygon_count": len(polygons),
            "survey_polygon_area_sum_km2": round(sum(p.area for p in polygons) / 1e6, 6),
            "survey_polygon_union_km2": round(footprint.area / 1e6, 6),
            "phases": {period: _phase(db, period, tree, footprint) for period in PERIODS},
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpkg", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = audit(args.gpkg)
    data = (json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as file:
        file.write(data)
    print(hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
