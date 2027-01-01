"""Сверка происхождения повторных записей химической базы Бонна."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

MISSING = {"", "--"}
COHORTS = {
    "137": "137-assaf28",
    "185": "185-bshe28",
}
BETH_SHEAN_TABLE_79 = {
    "BS 3": ("1.50", "280", "1.87"),
    "BS 17": ("3.13", "248", "2.18"),
    "BS 18": ("6.23", "291", "1.60"),
    "BS 22": ("3.28", "276", "1.85"),
}


def verified_files(manifest_path, raw_dir):
    manifest = json.loads(manifest_path.read_bytes())
    inputs = {}
    for entry in manifest["files"]:
        name = Path(entry["path"]).name
        content = (raw_dir / name).read_bytes()
        if len(content) != entry["size_bytes"] or hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise ValueError(f"{name}: исходные байты расходятся с манифестом")
        inputs[name] = content.decode("ascii").splitlines()
    return manifest, inputs


def fields(line):
    tokens = [token.strip() for token in line.split("&")]
    if len(tokens) % 2:
        if tokens[-1]:
            raise ValueError("Последнее поле строки не является завершающим разделителем")
        tokens.pop()
    return tokens


def element_names(header):
    if header[1] != "factor" or any(header[3::2]):
        raise ValueError("Заголовок не задаёт пары концентраций и погрешностей")
    return tuple(token.replace(" ", "") for token in header[2::2])


def measurement_rows(lines, elements):
    table = {}
    for line in lines:
        tokens = fields(line)
        if len(tokens) != 2 + 2 * len(elements):
            raise ValueError("Ширина измерительной строки не совпадает с заголовком")
        label = " ".join(tokens[0].split())
        values = tuple(None if token in MISSING else Decimal(token) for token in tokens[1:])
        if not label or label in table or values[0] is None or values[0] <= 0:
            raise ValueError("Пустая, повторная или недопустимая строка образца")
        for value, error in zip(values[1::2], values[2::2], strict=True):
            if (value is None) != (error is None):
                raise ValueError("Концентрация и погрешность должны отсутствовать совместно")
        table[label] = values
    return table


def read_tables(csv_lines, text_lines):
    elements = element_names(fields(csv_lines[1]))
    table = measurement_rows(csv_lines[2:], elements)
    if len(set(elements)) != len(elements) or len(elements) != 30:
        raise ValueError("Не воспроизведён набор из 30 элементов")

    starts = [index for index, line in enumerate(text_lines) if line.startswith("Sample")]
    panels = []
    text_elements = []
    for start, stop in zip(starts, starts[1:] + [len(text_lines)], strict=True):
        panel_elements = element_names(fields(text_lines[start]))
        panel = measurement_rows(text_lines[start + 1:stop], panel_elements)
        if panel.keys() != table.keys():
            raise ValueError("Ключи образцов различаются в текстовой и машинной версиях")
        text_elements.extend(panel_elements)
        panels.append(panel)
    if tuple(text_elements) != elements:
        raise ValueError("Наборы элементов различаются в TXT и CSV")
    for label, csv_row in table.items():
        reconstruction = []
        for panel in panels:
            if panel[label][0] != csv_row[0]:
                raise ValueError("Фактор различается в TXT и CSV")
            reconstruction.extend(panel[label][1:])
        if tuple(reconstruction) != csv_row[1:]:
            raise ValueError("Измерения или пропуски различаются в TXT и CSV")
    return elements, table, len(panels)


def metadata(table, panels):
    return {
        "sample_labels": len(table),
        "sample_counts_by_label_prefix": dict(sorted(Counter(
            label.split()[0] for label in table
        ).items())),
        "missing_concentration_error_pairs": sum(
            value is None for measurements in table.values() for value in measurements[1::2]
        ),
        "txt_panels_verified_against_csv": panels,
    }


def check_print_anchors(elements, table):
    indices = [1 + 2 * elements.index(element) for element in ("As", "Ba", "K%")]
    result = {}
    for printed, reference in BETH_SHEAN_TABLE_79.items():
        published = tuple(map(Decimal, reference))
        matches = [
            label for label, values in table.items()
            if tuple(values[index] for index in indices) == published
        ]
        if len(matches) != 1:
            raise ValueError("Печатный якорь из табл. 7.9 не получил однозначного совпадения")
        result[printed] = matches[0]
    return result


def audit(manifest_path, raw_dir):
    manifest, inputs = verified_files(manifest_path, raw_dir)
    parsed = {
        release: read_tables(inputs[f"{prefix}.csv"], inputs[f"{prefix}.txt"])
        for release, prefix in COHORTS.items()
    }
    elements, first, _ = parsed["137"]
    other_elements, second, _ = parsed["185"]
    if elements != other_elements:
        raise ValueError("Наборы элементов двух серий различаются")
    by_measurement = defaultdict(list)
    for label, measurements in second.items():
        by_measurement[measurements].append(label)
    shared_ids = first.keys() & second.keys()
    exact_matches = {label: by_measurement[values] for label, values in first.items()}
    duplicates_second = {label for hits in exact_matches.values() for label in hits}
    return {
        "audit": "E09-Bonn-NAA-lineage",
        "unit": "one laboratory sample row, concentrations and errors as published",
        "input_sha256": {Path(entry["path"]).name: entry["sha256"] for entry in manifest["files"]},
        "elements": len(elements),
        "releases": {release: metadata(table, panels) for release, (_, table, panels) in parsed.items()},
        "exact_label_overlap": len(shared_ids),
        "exact_label_and_vector_overlap": sum(first[label] == second[label] for label in shared_ids),
        "measurement_matches_137_to_185": dict(sorted(Counter(map(len, exact_matches.values())).items())),
        "shared_measurement_vectors": len(set(first.values()) & set(second.values())),
        "distinct_measurement_vectors_in_union": len(set(first.values()) | set(second.values())),
        "only_137_sample_rows_by_prefix": dict(sorted(Counter(
            label.split()[0] for label, hits in exact_matches.items() if not hits
        ).items())),
        "only_185_sample_rows_by_prefix": dict(sorted(Counter(
            label.split()[0] for label in second.keys() - duplicates_second
        ).items())),
        "unique_measurement_relabels": {
            label: hits[0] for label, hits in exact_matches.items() if len(hits) == 1 and label not in hits
        },
        "printed_table_79_three_element_anchors_in_185": check_print_anchors(elements, second),
        "megi_1_occurrences_by_release": {release: int("Megi 1" in table) for release, (_, table, _) in parsed.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Файл результата JSON")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Локальный снимок Боннской базы")
    args = parser.parse_args()
    manifest = Path(__file__).resolve().parents[1] / "data/manifests/E09-bonn-naa.json"
    result = audit(manifest, args.raw_dir)
    content = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as destination:
        destination.write(content)
    print(f'E09 NAA: общих векторов={result["shared_measurement_vectors"]}; '
          f'SHA-256={hashlib.sha256(content).hexdigest()}')


if __name__ == "__main__":
    main()
