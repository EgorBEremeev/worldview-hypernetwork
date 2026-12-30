"""Сводка наличия исходных полей для пилотного импорта T04."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


PILOT_PLACES = {
    "Ur": "912985",
    "Girsu": "912855",
    "Lagash": "959120263",
    "Umma": "44626252",
    "Nippur": "912910",
}


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_records(directory, source_id):
    qc = json.loads((directory / "qc.json").read_text(encoding="utf-8"))
    if qc["status"] != "completed" or qc["source_id"] != source_id:
        raise ValueError(f"{directory}: требуется завершённый staging источника {source_id}")
    for name in ("records.jsonl", "issues.jsonl"):
        if file_sha256(directory / name) != qc["outputs"][name]:
            raise ValueError(f"{directory / name}: не совпадает с хешем QC")

    input_records = directory / "records.jsonl"
    count = 0
    with input_records.open(encoding="utf-8") as stream:
        for count, line in enumerate(stream, start=1):
            record = json.loads(line)
            if (record["source_id"], record["release_id"]) != (source_id, qc["release_id"]):
                raise ValueError(f"{input_records}: расходится источник или релиз записи {count}")
            yield record
    if count != qc["counts"]["accepted_records"]:
        raise ValueError(f"{input_records}: число записей расходится с QC")


def labels(counts):
    return [
        {"value": value, "count": count}
        for value, count in sorted(counts.items(), key=lambda item: (-item[1], item[0] or ""))
    ]


def oracc_coverage(records, date_fields):
    provenance = Counter()
    genres = Counter()
    periods = Counter()
    sites = {
        label: {
            "records": 0, "ur_iii_administrative": 0,
            "periods": Counter(), "genres": Counter(), "date_labels": Counter(),
            "ur_iii_administrative_date_labels": Counter(),
        }
        for label in PILOT_PLACES
    }
    distinct_ids = set()
    bdtns_references = Counter()
    ur_iii_administrative_total = 0
    for record in records:
        source_record_id = record["source_record_id"]
        if source_record_id in distinct_ids:
            raise ValueError(f"SRC-008: повтор ID в принятом staging: {source_record_id}")
        distinct_ids.add(source_record_id)
        native = record["native"]
        bdtns_id = native.get("bdtns_id")
        if isinstance(bdtns_id, str) and bdtns_id:
            bdtns_references[bdtns_id] += 1
        place, period, genre = (native.get(field) for field in ("provenience", "period", "genre"))
        provenance[place] += 1
        periods[period] += 1
        genres[genre] += 1
        ur_iii_administrative = period == "Ur III" and genre == "Administrative"
        ur_iii_administrative_total += ur_iii_administrative
        if place in sites:
            summary = sites[place]
            summary["records"] += 1
            summary["ur_iii_administrative"] += ur_iii_administrative
            summary["periods"][period] += 1
            summary["genres"][genre] += 1
            for field in date_fields:
                value = native.get(field)
                if value is not None and value != "":
                    summary["date_labels"][field] += 1
                    if ur_iii_administrative:
                        summary["ur_iii_administrative_date_labels"][field] += 1

    for summary in sites.values():
        summary["periods"] = labels(summary["periods"])
        summary["genres"] = labels(summary["genres"])
        summary["nonempty_native_date_fields"] = {
            field: summary["date_labels"][field] for field in date_fields
        }
        summary["ur_iii_administrative_nonempty_native_date_fields"] = {
            field: summary["ur_iii_administrative_date_labels"][field] for field in date_fields
        }
        del summary["date_labels"], summary["ur_iii_administrative_date_labels"]
    return {
        "accepted_catalogue_records": len(distinct_ids),
        "ur_iii_administrative_total": ur_iii_administrative_total,
        "records_with_bdtns_reference": sum(bdtns_references.values()),
        "distinct_bdtns_references": len(bdtns_references),
        "native_provenience": labels(provenance),
        "native_period": labels(periods),
        "native_genre": labels(genres),
        "pilot_labels_exact": sites,
    }


def object_collection(value):
    if isinstance(value, list) and all(isinstance(item, dict) for item in value):
        return value
    return None


def count_attestations(items):
    if items is None:
        return None
    attestations = [object_collection(item.get("attestations")) for item in items]
    if any(entry is None for entry in attestations):
        return None
    return sum(map(len, attestations))


def pleiades_coverage(records):
    by_id = {}
    for record in records:
        source_record_id = record["source_record_id"]
        if source_record_id in by_id:
            raise ValueError(f"SRC-006: повтор ID в принятом staging: {source_record_id}")
        by_id[source_record_id] = record["native"]

    result = {}
    for label, place_id in PILOT_PLACES.items():
        native = by_id.get(place_id)
        if native is None:
            result[label] = {"expected_place_id": place_id, "present_in_staging": False}
            continue
        locations = object_collection(native.get("locations"))
        names = object_collection(native.get("names"))
        result[label] = {
            "place_id": place_id,
            "present_in_staging": True,
            "locations": None if locations is None else len(locations),
            "locations_with_geometry": None if locations is None else sum(
                item.get("geometry") is not None for item in locations
            ),
            "location_attestations": count_attestations(locations),
            "names": None if names is None else len(names),
            "name_attestations": count_attestations(names),
        }
    return {"accepted_place_records": len(by_id), "pilot_place_candidates": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracc", type=Path, required=True, help="каталог staging SRC-008")
    parser.add_argument("--pleiades", type=Path, required=True, help="каталог staging SRC-006")
    parser.add_argument("--date-field", action="append", required=True, help="имя поля даты каталога ORACC")
    parser.add_argument("--out", type=Path, required=True, help="новый JSON в data/staging/")
    args = parser.parse_args()
    output_path = args.out.resolve()
    staging_root = (Path.cwd() / "data/staging").resolve()
    if output_path == staging_root or not output_path.is_relative_to(staging_root):
        parser.error("--out должен находиться внутри data/staging/")
    try:
        observations = {
            "schema_version": "1.0",
            "source_scope": "catalogue_and_gazetteer_staging",
            "oracc": oracc_coverage(read_records(args.oracc, "SRC-008"), args.date_field),
            "pleiades": pleiades_coverage(read_records(args.pleiades, "SRC-006")),
            "inputs": {
                "SRC-008": file_sha256(args.oracc / "qc.json"),
                "SRC-006": file_sha256(args.pleiades / "qc.json"),
            },
        }
        with output_path.open("x", encoding="utf-8", newline="\n") as destination:
            json.dump(observations, destination, ensure_ascii=False, indent=2, allow_nan=False)
            destination.write("\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Аудит остановлен: {exc}\n")


if __name__ == "__main__":
    main()
