"""Агрегат пригодности пространственных сеток Южного Леванта."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from itertools import combinations
from pathlib import Path

if __package__:
    from .audit_e10_south_levant import FIELD_RE, PERIODS, verify_raw
else:
    from audit_e10_south_levant import FIELD_RE, PERIODS, verify_raw


_REQUIRED = {"SiteID", "Period", "Easting", "Northing", "LocQual"}
_RADII = {"A": 0, "B": 1000, "C": 3000, "D": 5000}
_SIZES = (25000, 50000, 100000, 200000)
_SHARED_SHIFT = (12500, 12500)


@dataclass(frozen=True)
class Location:
    x: Fraction | str
    y: Fraction | str
    quality: str

    @property
    def recognized(self):
        return isinstance(self.x, Fraction) and isinstance(self.y, Fraction) and self.quality in _RADII


def _coordinate(text):
    token = text.strip()
    try:
        value = Decimal(token)
    except InvalidOperation:
        return token
    return Fraction(value) if value.is_finite() else token


def _location(row):
    return Location(_coordinate(row["Easting"]), _coordinate(row["Northing"]), row["LocQual"].strip())


def _nominal_cell(x, y, side, origin):
    return (x - origin[0]) // side, (y - origin[1]) // side


def _possible_cells(x, y, radius, side, origin):
    if radius == 0:
        return {_nominal_cell(x, y, side, origin)}

    origin_x, origin_y = origin
    # Ячейка замкнута для радиуса > 0. На точной нижней границе диска
    # учитывается также ячейка с другой стороны границы.
    first_x = -((origin_x - x + radius) // side) - 1
    last_x = (x + radius - origin_x) // side
    first_y = -((origin_y - y + radius) // side) - 1
    last_y = (y + radius - origin_y) // side
    result = set()
    for i in range(first_x, last_x + 1):
        left = origin_x + i * side
        dx = max(left - x, 0, x - (left + side))
        for j in range(first_y, last_y + 1):
            bottom = origin_y + j * side
            dy = max(bottom - y, 0, y - (bottom + side))
            if dx * dx + dy * dy <= radius * radius:
                result.add((i, j))
    return result


def _phase_locations(rows):
    by_id = defaultdict(list)
    blank = 0
    for row in rows:
        site_id = row["SiteID"]
        if site_id.strip():
            by_id[site_id].append(_location(row))
        else:
            blank += 1
    resolved = {}
    counts = Counter()
    for site_id, triplets in by_id.items():
        distinct = set(triplets)
        counts["duplicate_site_phase_keys"] += len(triplets) > 1
        counts["extra_rows_in_duplicate_keys"] += len(triplets) - 1
        counts["identical_triplet_rows_collapsed"] += len(triplets) - len(distinct)
        counts["pairs_with_unrecognized_triplets"] += any(not item.recognized for item in distinct)
        if len(distinct) > 1:
            counts["conflicting_site_phase_keys"] += 1
        elif triplets[0].recognized:
            resolved[site_id] = triplets[0]
        else:
            counts["single_unrecognized_triplet_keys"] += 1
    return by_id, resolved, {
        "rows": len(rows),
        "rows_without_site_id": blank,
        "distinct_site_phase_keys": len(by_id),
        "resolved_site_phase_keys": len(resolved),
        **{key: counts[key] for key in (
            "duplicate_site_phase_keys", "extra_rows_in_duplicate_keys", "identical_triplet_rows_collapsed",
            "pairs_with_unrecognized_triplets", "conflicting_site_phase_keys", "single_unrecognized_triplet_keys",
        )},
        "unrecognized_triplet_rows": sum(not triplet.recognized for triplets in by_id.values() for triplet in triplets),
        "recognized_pair_counts_by_quality": {
            quality: sum(location.quality == quality for location in resolved.values()) for quality in _RADII
        },
    }


def _phase_intersections(by_phase, resolved):
    output = {}
    changed_any = set()
    for left, right in combinations(PERIODS, 2):
        shared = by_phase[left].keys() & by_phase[right].keys()
        counts = Counter()
        for site_id in shared:
            first, second = resolved[left].get(site_id), resolved[right].get(site_id)
            if first is None or second is None:
                counts["unresolved_either_phase"] += 1
                continue
            coordinates_changed = (first.x, first.y) != (second.x, second.y)
            quality_changed = first.quality != second.quality
            if coordinates_changed or quality_changed:
                changed_any.add(site_id)
            if coordinates_changed and quality_changed:
                counts["coordinates_and_quality_changed"] += 1
            elif coordinates_changed:
                counts["coordinates_only_changed"] += 1
            elif quality_changed:
                counts["quality_only_changed"] += 1
            else:
                counts["same_triplet"] += 1
        output[f"{left} / {right}"] = {
            "shared_site_ids": len(shared),
            **{key: counts[key] for key in (
                "same_triplet", "coordinates_only_changed", "quality_only_changed",
                "coordinates_and_quality_changed", "unresolved_either_phase",
            )},
        }
    return {"phase_pairs": output, "distinct_site_ids_with_at_least_one_triplet_change": len(changed_any)}


def _grid(locations, side, origin):
    nominal = Counter()
    certain_cells, possible_cells = set(), set()
    ambiguity, totals = Counter(), Counter()
    for location in locations:
        point = _nominal_cell(location.x, location.y, side, origin)
        cells = _possible_cells(location.x, location.y, _RADII[location.quality], side, origin)
        if point not in cells:
            raise ValueError("Полузакрытая номинальная ячейка отсутствует среди возможных")
        nominal[point] += 1
        totals[location.quality] += 1
        possible_cells.update(cells)
        if len(cells) == 1:
            certain_cells.add(point)
        else:
            ambiguity[location.quality] += 1

    n = len(locations)
    lower = len(certain_cells)
    upper = min(n, len(possible_cells))
    if not lower <= len(nominal) <= upper:
        raise ValueError("Нарушена вложенность границ числа занятых ячеек")
    uncertain = sum(ambiguity.values())
    return nominal, {
        "origin_m": list(origin),
        "resolved_site_phase_keys": n,
        "nominal_occupied_cells": len(nominal),
        "unambiguous_site_ids": n - uncertain,
        "ambiguous_site_ids": uncertain,
        "occupied_cells_lower_bound": lower,
        "occupied_cells_upper_bound": upper,
        "possible_union_cells": len(possible_cells),
        "by_quality": {
            quality: {
                "sites": totals[quality],
                "ambiguous": ambiguity[quality],
                "ambiguous_share": ambiguity[quality] / totals[quality] if totals[quality] else None,
            }
            for quality in _RADII
        },
    }


def _lift_counter(fine, ratio):
    lifted = Counter()
    for (x, y), count in fine.items():
        lifted[x // ratio, y // ratio] += count
    return lifted


def _phase_grids(locations):
    summaries, counters = {}, {}
    for side in _SIZES:
        half = side // 2
        origins = {
            "base": (0, 0),
            "half_x": (half, 0),
            "half_y": (0, half),
            "half_xy": (half, half),
            "shared_12500_xy": _SHARED_SHIFT,
        }
        summaries[str(side)], counters[side] = {}, {}
        for label, origin in origins.items():
            nominal, summary = _grid(locations, side, origin)
            summaries[str(side)][label] = summary
            counters[side][label] = nominal

    checks = {}
    for label in ("base", "shared_12500_xy"):
        fine = counters[_SIZES[0]][label]
        checks[label] = {}
        for side in _SIZES:
            direct = counters[side][label]
            lifted = _lift_counter(fine, side // _SIZES[0])
            equal = direct == lifted
            counts_equal = direct.total() == lifted.total() == len(locations)
            if not (equal and counts_equal):
                raise ValueError("Номинальные счётчики не сохраняются при подъёме из 25 км")
            checks[label][str(side)] = {
                "nominal_counters_equal": equal,
                "site_counts_preserved": counts_equal,
                "direct_occupied_cells": len(direct),
                "lifted_occupied_cells": len(lifted),
            }
    return summaries, checks


def make_aggregate(csv_bytes, txt_bytes):
    text = csv_bytes.decode("utf-8-sig", errors="strict")
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    fields = reader.fieldnames or []
    if len(fields) != len(set(fields)) or not _REQUIRED.issubset(fields):
        raise ValueError("CSV: неполный или дублированный заголовок")
    rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("CSV: ширина строки отличается от заголовка")
    description = txt_bytes.decode("utf-8-sig", errors="strict")
    documented = set(FIELD_RE.findall(description))
    if not _REQUIRED.issubset(documented) or description.count("UTM36N") < 2:
        raise ValueError("TXT: отсутствует описание обязательных полей или UTM36N")
    if not all(token in description for token in ("A = Exact coordinates", "B = The site is within a 1km",
                                                  "C = The site is within a 3km", "D = The site is within a 5km")):
        raise ValueError("TXT: описание LocQual расходится с радиусами карточки")

    pairs = Counter((row["SiteID"], row["Period"]) for row in rows if row["SiteID"].strip())
    broad = {row["SiteID"] for row in rows if row["Period"] == "Late Bronze Age" and row["SiteID"].strip()}
    quality_counts = Counter(row["LocQual"].strip() for row in rows)
    dataset = {
        "location_quality_rows_all_periods": {
            **{quality: quality_counts[quality] for quality in _RADII},
            "blank": quality_counts[""],
            "unrecognized_nonblank": sum(count for quality, count in quality_counts.items() if quality and quality not in _RADII),
        },
        "csv_rows": len(rows),
        "csv_header_fields": len(fields),
        "txt_documented_fields": len(documented),
        "csv_fields_without_txt_description": sorted(set(fields) - documented),
        "txt_fields_missing_from_csv": sorted(documented - set(fields)),
        "rows_without_site_id": sum(not row["SiteID"].strip() for row in rows),
        "rows_without_phase": sum(not row["Period"].strip() for row in rows),
        "distinct_site_phase_keys": len(pairs),
        "duplicate_site_phase_keys": sum(count > 1 for count in pairs.values()),
        "extra_rows_within_duplicate_site_phase_keys": sum(count - 1 for count in pairs.values()),
    }
    by_phase, resolved, phases = {}, {}, {}
    for period in PERIODS:
        by_phase[period], resolved[period], diagnostics = _phase_locations([row for row in rows if row["Period"] == period])
        locations = list(resolved[period].values())
        grids, checks = _phase_grids(locations)
        phases[period] = {"location_audit": diagnostics, "grid_by_side_m": grids, "nested_aggregation_from_25km": checks}

    return {
        "audit": "E09-south-levant-settlement-grid",
        "unit": "exact site identifier × exact source phase",
        "input_sha256": {
            "archaeo_sites.csv": hashlib.sha256(csv_bytes).hexdigest(),
            "archaeo_sites.txt": hashlib.sha256(txt_bytes).hexdigest(),
        },
        "location_system_declared_by_source": "UTM36N",
        "location_quality_radius_m": _RADII,
        "dataset_audit": dataset,
        "phase_resolution": {
            "broad_late_bronze_age_site_ids": len(broad),
            "broad_late_bronze_age_site_ids_without_any_target_phase": len(broad - set().union(*by_phase.values())),
        },
        "cross_phase_triplet_comparison": _phase_intersections(by_phase, resolved),
        "phases": phases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/E10-SOUTH-LEVANT-2025"))
    parser.add_argument("--out", type=Path, required=True, help="новый файл агрегатов JSON")
    args = parser.parse_args()
    try:
        result = make_aggregate(*verify_raw(args.raw_dir))
        payload = (json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as destination:
            destination.write(payload)
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        parser.exit(2, f"E09: {error}\n")
    print(f"E09: агрегат создан, SHA-256={hashlib.sha256(payload).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
