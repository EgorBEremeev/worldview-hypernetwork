"""Проверка расширенного снимка химических измерений из Бонна."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from audit_e09_bonn_naa import element_names, fields, measurement_rows, metadata, read_tables, verified_files


def read_northern_tables(csv_lines, text_lines):
    elements = element_names(fields(csv_lines[1]))
    data = measurement_rows(csv_lines[2:], elements)
    if len(set(elements)) != len(elements):
        raise ValueError("Повторяющийся элемент в машинной таблице")
    starts = [index for index, line in enumerate(text_lines) if line.lstrip().startswith("Sample")]
    grouped_panels = defaultdict(dict)
    summary_rows = 0
    for start, stop in zip(starts, starts[1:] + [len(text_lines)], strict=True):
        group = element_names(fields(text_lines[start]))
        sample_lines = []
        for line in text_lines[start + 1:stop]:
            tokens = fields(line)
            if not tokens[1] and " ".join(tokens[0].split()) in {"ave. error", "in %"}:
                summary_rows += 1
            else:
                sample_lines.append(line)
        records = measurement_rows(sample_lines, group)
        if grouped_panels[group].keys() & records.keys():
            raise ValueError("Образец повторяется на нескольких страницах панели")
        grouped_panels[group].update(records)
    if tuple(element for group in grouped_panels for element in group) != elements:
        raise ValueError("Разные элементы в машинной и текстовой таблице")
    for group, records in grouped_panels.items():
        if records.keys() != data.keys():
            raise ValueError("Идентификаторы образцов различаются между TXT и CSV")
        for label, row in records.items():
            if row != signature(data[label], elements, group):
                raise ValueError("Разные измерения в TXT и CSV")
    return elements, data, len(grouped_panels), summary_rows


def signature(row, fields_in_row, selected_fields):
    ordered_fields = [fields_in_row.index(element) for element in selected_fields]
    return (row[0],) + tuple(
        row[1 + 2 * field + offset] for field in ordered_fields for offset in range(2)
    )


def compare(northern_elements, northern, prior_elements, prior):
    common = tuple(element for element in northern_elements if element in prior_elements)
    north_vectors = {signature(row, northern_elements, common) for row in northern.values()}
    prior_vectors = {signature(row, prior_elements, common) for row in prior.values()}
    return {
        "common_elements": len(common),
        "exact_common_projected_vectors": len(north_vectors & prior_vectors),
        "exact_common_labels": len(northern.keys() & prior.keys()),
    }


def audit(repo_root, raw_dir):
    manifests = repo_root / "data/manifests"
    manifest, recent = verified_files(manifests / "E09-bonn-naa-northern.json", raw_dir)
    _, prior_files = verified_files(repo_root / manifest["prior_snapshot"], raw_dir)
    elements, northern, panels, summaries = read_northern_tables(
        recent["182-isnaa.csv"], recent["182-isnaa.txt"]
    )
    overlaps = {}
    for stem in ("137-assaf28", "185-bshe28"):
        previous, data, _ = read_tables(prior_files[f"{stem}.csv"], prior_files[f"{stem}.txt"])
        overlaps[stem] = compare(elements, northern, previous, data)
    return {
        "input_sha256": {Path(entry["path"]).name: entry["sha256"] for entry in manifest["files"]},
        "co_catalogued_as": manifest["index_urls"],
        "northern_sample": {
            "elements": len(elements),
            "distinct_full_measurement_vectors": len(set(northern.values())),
            "txt_header_statistics_rows_excluded": summaries,
            **metadata(northern, panels),
        },
        "overlap_with_prior_snapshots": overlaps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Файл результата JSON")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Локальный снимок Боннской базы")
    args = parser.parse_args()
    result = audit(Path(__file__).resolve().parents[1], args.raw_dir)
    payload = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as destination:
        destination.write(payload)
    print(f'E09 NAA 182/249: SHA-256={hashlib.sha256(payload).hexdigest()}')


if __name__ == "__main__":
    main()
