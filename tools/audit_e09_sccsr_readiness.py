"""Проверить гранулярность источников для предварительного отбора E09."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

SNAPSHOTS = {
    "0634a7bf3b6470eb127ea5933cd85327a19c872fe95e16df67f5ad43606c7d14": "v1",
    "fff29d5195d32dfdaf5476757bcf5f28dab87438b38d960a7d3a2cbd4b5c637b": "v3",
}
REGIONS = {"Levant", "Southern Levant", "Ancient Judah", "Ancient Israel/Judea"}
EARLIEST, LATEST = -1300, -950
UNKNOWN = {"I don't know", "Field doesn't know"}
BIBLIOGRAPHY_QUESTIONS = {"2330", "4651", "4652", "7598", "7599"}


def select_entries(archive):
    region_labels = defaultdict(set)
    with io.TextIOWrapper(archive.open("region_data.csv"), encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            region_labels[record["region_id"]].add(record["region_name"])
    entries = {}
    with io.TextIOWrapper(archive.open("entry_data.csv"), encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            names = REGIONS & region_labels[record["region_id"]]
            start, end = int(record["year_from"]), int(record["year_to"])
            if names and start <= LATEST and end >= EARLIEST:
                key = record["entry_id"]
                if key in entries:
                    raise ValueError(f"Дублированный идентификатор выбранной записи: {key}")
                entries[key] = {"title": record["entry_name"], "regions": sorted(names),
                                "from": start, "to": end, "poll": record["poll_name"],
                                "data_source": record["data_source"], "answers": Counter()}
    return entries


def summarize_answers(archive, entries):
    bibliography = defaultdict(set)
    with io.TextIOWrapper(archive.open("answerset.csv"), encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            key = record["entry_id"]
            if key not in entries:
                continue
            start, end = int(record["year_from"]), int(record["year_to"])
            answer, notes = record["answer"].strip(), record["notes"].strip()
            counts = entries[key]["answers"]
            counts["rows"] += 1
            counts["interval_contained_in_window"] += EARLIEST <= start <= end <= LATEST
            counts["explicit_unknown"] += answer in UNKNOWN
            counts["value_negative_one"] += record["answer_value"] == "-1"
            counts["has_notes"] += notes not in {"", "NA"}
            if record["question_id"] in BIBLIOGRAPHY_QUESTIONS and answer not in {"", "NA"}:
                counts["bibliography_rows"] += 1
                bibliography[key].add(" ".join(answer.casefold().split()))
    return [
        {"entries": [left, right], "exact_shared_bibliography_labels": len(bibliography[left] & bibliography[right])}
        for left, right in combinations(sorted(entries), 2)
    ]


def audit(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest not in SNAPSHOTS:
        raise ValueError(f"Ожидался проверенный Git-снимок SCCSR v1 или v3, получен SHA-256 {digest}")
    csv.field_size_limit(16 * 1024**2)
    with ZipFile(path) as archive:
        entries = select_entries(archive)
        pairs = summarize_answers(archive, entries)
    totals = sum((entry["answers"] for entry in entries.values()), Counter())
    totals.setdefault("interval_contained_in_window", 0)
    return {
        "release_tag": SNAPSHOTS[digest], "source_sha256": digest, "source_size": path.stat().st_size,
        "region_labels": sorted(REGIONS), "selection_interval": [EARLIEST, LATEST],
        "entries": entries, "aggregate_answers": totals, "bibliographic_overlaps": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Официальный drh_tables.zip")
    parser.add_argument("--out", type=Path, required=True, help="Файл результата JSON")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(audit(args.archive), ensure_ascii=False, indent=2)
                          + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
