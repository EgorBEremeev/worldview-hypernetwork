"""Deterministic aggregate audit of South Levant site-phase coverage; no locators emitted."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


PERIODS = ("Late Bronze Age II", "Late Bronze Age III", "Iron Age I")
EXPECTED_FILES = {
    "archaeo_sites.csv": {
        "size_bytes": 3_991_075,
        "sha256": "baabd1a5d6da2b7fdfca70662b3de03563c4a9b4d238ee6018022eaad66939c9",
        "git_blob_sha1": "14e07b40ed81bc78d472b9463b4702a783754236",
    },
    "archaeo_sites.txt": {
        "size_bytes": 2_818,
        "sha256": "01fc4b322af7bcd74691d2f8c415ea4db85c9772f042a0b42017de36baeb6348",
        "git_blob_sha1": "692976aa0e5a16571f2447e91ec18eb14552502f",
    },
}
REQUIRED = {"SiteID", "Period", "StartDate", "EndDate", "SizeQual", "LocQual", "Source", "SourceID"}
COORDINATE_FIELDS = {"Latitude", "Longitude", "Northing", "Easting"}
SITE_LOCATOR_FIELDS = {"SiteID", "Name", "NameAlt", "AncientName", "SourceID", "AltSourceID", "Pages", "AltSourcePages"}
FIELD_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s+\([^)]*\):", re.MULTILINE)


def verify_raw(raw_dir: Path) -> tuple[bytes, bytes]:
    content = {}
    for name, expected in EXPECTED_FILES.items():
        data = (raw_dir / name).read_bytes()
        if len(data) != expected["size_bytes"]:
            raise ValueError(f"{name}: unexpected byte count")
        if hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise ValueError(f"{name}: SHA-256 mismatch")
        blob = hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()
        if blob != expected["git_blob_sha1"]:
            raise ValueError(f"{name}: Git blob SHA-1 mismatch")
        content[name] = data
    return content["archaeo_sites.csv"], content["archaeo_sites.txt"]


def quality_counts(rows: list[dict[str, str]], field: str) -> dict[str, int]:
    counts = Counter()
    for row in rows:
        value = (row.get(field) or "").strip()
        counts[value if value in {"A", "B", "C", "D"} else ("unknown" if not value else "other")] += 1
    return {key: counts.get(key, 0) for key in ("A", "B", "C", "D", "unknown", "other") if counts.get(key, 0)}


def source_summary(rows: list[dict[str, str]]) -> dict[str, object]:
    keys = []
    missing = 0
    alt_present = 0
    for row in rows:
        sid = (row.get("SourceID") or "").strip()
        source = (row.get("Source") or "").strip()
        if not sid and not source:
            missing += 1
        else:
            keys.append((source, sid))
        alt_present += bool((row.get("AltSourceID") or "").strip() or (row.get("AltSource") or "").strip())
    counts = Counter(keys)
    n = len(rows)
    return {
        "distinct_primary_source_reference_pairs": len(counts),
        "rows_without_primary_source_reference": missing,
        "rows_with_alternative_source": alt_present,
        "largest_primary_source_share": (max(counts.values()) / n) if counts and n else None,
    }


def date_summary(rows: list[dict[str, str]]) -> dict[str, object]:
    pairs = Counter(((row.get("StartDate") or "").strip(), (row.get("EndDate") or "").strip()) for row in rows)
    starts, ends = [], []
    invalid = 0
    for start, end in pairs:
        try:
            starts.append(int(start))
            ends.append(int(end))
        except ValueError:
            invalid += pairs[(start, end)]
    return {
        "distinct_start_end_pairs": len(pairs),
        "rows_with_noninteger_date_boundary": invalid,
        "minimum_start_date": min(starts) if starts else None,
        "maximum_end_date": max(ends) if ends else None,
    }


def phase_summary(rows: list[dict[str, str]]) -> dict[str, object]:
    ids = [(row.get("SiteID") or "") for row in rows]
    valid_ids = [value for value in ids if value.strip()]
    unique = set(valid_ids)
    return {
        "phase_rows": len(rows),
        "distinct_exact_site_ids": len(unique),
        "rows_with_blank_site_id": len(ids) - len(valid_ids),
        "extra_rows_beyond_one_per_site_id": len(valid_ids) - len(unique),
        "size_quality": quality_counts(rows, "SizeQual"),
        "location_quality": quality_counts(rows, "LocQual"),
        "primary_sources": source_summary(rows),
        "dates": date_summary(rows),
    }


def make_aggregate(csv_bytes: bytes, txt_bytes: bytes) -> dict[str, object]:
    text = csv_bytes.decode("utf-8-sig", errors="strict")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    fields = reader.fieldnames or []
    if len(fields) != len(set(fields)) or not REQUIRED.issubset(fields):
        raise ValueError("CSV header is duplicated or missing required analysis fields")
    rows = list(reader)
    if any(None in row for row in rows):
        raise ValueError("CSV row has more cells than the header")
    all_ids = [(row.get("SiteID") or "") for row in rows if (row.get("SiteID") or "").strip()]
    site_period_counts = Counter(
        (row.get("SiteID") or "", row.get("Period") or "")
        for row in rows
        if (row.get("SiteID") or "").strip()
    )
    periods = {period: [row for row in rows if row.get("Period") == period] for period in PERIODS}
    sets = {period: {row.get("SiteID") or "" for row in phase_rows if (row.get("SiteID") or "").strip()} for period, phase_rows in periods.items()}
    pairs = ((PERIODS[0], PERIODS[1]), (PERIODS[1], PERIODS[2]), (PERIODS[0], PERIODS[2]))
    intersections = {}
    for left, right in pairs:
        shared = sets[left] & sets[right]
        union = sets[left] | sets[right]
        intersections[f"{left}__to__{right}"] = {
            "left_sites_attested": len(sets[left]),
            "right_sites_attested": len(sets[right]),
            "same_exact_site_ids_attested_in_both": len(shared),
            "left_only_attested_ids": len(sets[left] - sets[right]),
            "right_only_attested_ids": len(sets[right] - sets[left]),
            "jaccard_of_attested_id_sets": len(shared) / len(union) if union else None,
        }
    documented = set(FIELD_RE.findall(txt_bytes.decode("utf-8-sig", errors="strict")))
    header = set(fields)
    extras = sorted(header - documented)
    missing = sorted(documented - header)
    safe_extras = [field for field in extras if field not in COORDINATE_FIELDS and field not in SITE_LOCATOR_FIELDS]
    safe_missing = [field for field in missing if field not in COORDINATE_FIELDS and field not in SITE_LOCATOR_FIELDS]
    result = {
        "analysis_version": "1.0",
        "unit": "published site-phase CSV row; exact SiteID used only for aggregate intersections",
        "dataset_totals": {
            "csv_rows": len(rows),
            "distinct_exact_site_ids": len(set(all_ids)),
            "distinct_exact_site_period_keys": len(site_period_counts),
            "duplicate_site_period_keys": sum(count > 1 for count in site_period_counts.values()),
            "extra_rows_within_duplicate_site_period_keys": sum(count - 1 for count in site_period_counts.values() if count > 1),
            "published_site_count_in_article": 5542,
            "published_site_phase_count_in_article": 14142,
            "csv_rows_minus_published_site_phase_count": len(rows) - 14142,
            "distinct_site_period_keys_minus_published_site_phase_count": len(site_period_counts) - 14142,
            "distinct_period_labels": len({row.get("Period", "") for row in rows}),
            "missing_site_id_rows": sum(not (row.get("SiteID") or "").strip() for row in rows),
        },
        "field_documentation": {
            "csv_header_field_count": len(fields),
            "txt_documented_field_count": len(documented),
            "undocumented_nonlocator_fields": safe_extras,
            "undocumented_coordinate_or_locator_field_count": len(extras) - len(safe_extras),
            "documented_nonlocator_fields_missing_from_csv": safe_missing,
            "documented_coordinate_or_locator_fields_missing_from_csv_count": len(missing) - len(safe_missing),
        },
        "phases": {period: phase_summary(phase_rows) for period, phase_rows in periods.items()},
        "exact_site_id_attestation_intersections": intersections,
        "interpretation": "An ID absent from a later phase means no attestation in this dataset slice, not demonstrated abandonment or population loss. Site-phase dates and source coverage are heterogeneous; IDs are internal to this dataset.",
    }
    if any(key.lower() in {field.lower() for field in SITE_LOCATOR_FIELDS | COORDINATE_FIELDS} for key in result):
        raise AssertionError("unsafe output key")
    return result


def self_test() -> None:
    a = {"1", "2", "3"}
    b = {"2", "3", "4"}
    c = {"3", "4"}
    assert len(a & b) == 2 and len(b & c) == 2 and len(a & c) == 1
    assert len(a - b) == 1 and len(b - a) == 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="новый JSON в experiments/runs/")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/E10-SOUTH-LEVANT-2025"))
    args = parser.parse_args()
    self_test()
    csv_bytes, txt_bytes = verify_raw(args.raw_dir)
    first = make_aggregate(csv_bytes, txt_bytes)
    second = make_aggregate(csv_bytes, txt_bytes)
    if first != second:
        raise ValueError("aggregate determinism check failed")
    out = args.out if args.out.is_absolute() else Path.cwd() / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(first, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with out.open("xb") as handle:
        handle.write(payload)
    print(f"Агрегат создан без координат и SiteID: {out}")
    print(f"CSV rows={first['dataset_totals']['csv_rows']} distinct_site_ids={first['dataset_totals']['distinct_exact_site_ids']}")
    print(f"CSV rows minus published site phases={first['dataset_totals']['csv_rows_minus_published_site_phase_count']}")
    print(f"Aggregate self-check=pass bytes={len(payload)} sha256={hashlib.sha256(payload).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
