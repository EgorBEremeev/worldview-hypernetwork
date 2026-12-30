"""Инвентаризация форм нативных дат ORACC и геометрий Pleiades."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from audit_t04_pilot import PILOT_PLACES, file_sha256, read_records


_ABSENT = object()
_MARKERS = re.compile(r"[0Xx]+(?:[ .-]+[0Xx]+)*")


def date_shape(value):
    """Форма строки. Ни одна категория сама по себе не даёт календарный год."""
    if value is _ABSENT:
        return "absent_key"
    if value is None:
        return "null"
    if not isinstance(value, str):
        return "nonstring"
    if not value.strip():
        return "blank"
    if _MARKERS.fullmatch(value.strip()):
        return "only_zero_x_groups"
    if len(value.split(" - ")) == 3:
        return "three_spaced_hyphen_parts"
    if len(value.split(".")) == 4:
        return "four_dot_parts"
    return "other_literal_shape"


def inventory(oracc, pleiades):
    dates = Counter()
    sites = {place: Counter() for place in PILOT_PLACES}
    for record in read_records(oracc, "SRC-008"):
        native = record["native"]
        shape = date_shape(native.get("date_of_origin", _ABSENT))
        dates[shape] += 1
        place = native.get("provenience")
        if place in sites and (native.get("period"), native.get("genre")) == ("Ur III", "Administrative"):
            sites[place][shape] += 1

    places = {}
    for record in read_records(pleiades, "SRC-006"):
        counts = Counter()
        locations = record["native"].get("locations")
        if isinstance(locations, list):
            for location in locations:
                geometry = location.get("geometry") if isinstance(location, dict) else None
                counts[geometry["type"] if isinstance(geometry, dict) and "type" in geometry else "unknown"] += 1
        places[record["source_record_id"]] = {
            "location_count": len(locations) if isinstance(locations, list) else None,
            "geometry_types": dict(counts) if isinstance(locations, list) else None,
        }

    return {
        "schema_version": "1.0",
        "inputs_qc_sha256": {
            "SRC-008": file_sha256(oracc / "qc.json"),
            "SRC-006": file_sha256(pleiades / "qc.json"),
        },
        "oracc_date_shapes": dates,
        "pilot_ur_iii_administrative_date_shapes": sites,
        "pleiades_location_geometry_types_by_place": places,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracc", type=Path, required=True)
    parser.add_argument("--pleiades", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = inventory(args.oracc, args.pleiades)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"Инвентаризация остановлена: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
