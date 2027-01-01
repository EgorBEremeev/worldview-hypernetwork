"""Проверка географических ядер с раздельными зарегистрированными источниками."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from pathlib import Path

if __package__:
    from .audit_e09_settlement_grid import PERIODS, _RADII, _SIZES, _location, _nominal_cell
    from .audit_e09_survey_dependence import _csv_key_audit, _read_csv, _source_labels, _verified_inputs
else:
    from audit_e09_settlement_grid import PERIODS, _RADII, _SIZES, _location, _nominal_cell
    from audit_e09_survey_dependence import _csv_key_audit, _read_csv, _source_labels, _verified_inputs

AXES = ("Easting", "Northing")
METHODS = ("nominal", "locqual_radius")


@dataclass(frozen=True)
class Observation:
    site: int
    phase: str
    x: Fraction
    y: Fraction
    radius: int
    labels: frozenset[str]


@dataclass(frozen=True)
class Core:
    sites: frozenset[int]
    labels: frozenset[str]
    phase_counts: dict[str, int]

    @property
    def size(self):
        return sum(self.phase_counts.values())


def make_core(records, phases):
    counts = Counter(record.phase for record in records)
    return Core(
        frozenset(record.site for record in records),
        frozenset(label for record in records for label in record.labels),
        {phase: counts[phase] for phase in phases},
    )


def observed_sample(rows_by_key, labels_by_key):
    sample = []
    missing = Counter()
    for (site, phase), rows in rows_by_key.items():
        triplets = {_location(row) for row in rows}
        if len(triplets) != 1 or not next(iter(triplets)).recognized:
            missing["ambiguous_or_unrecognized_location"] += 1
            continue
        labels = labels_by_key[site, phase]
        if not labels:
            missing["no_registered_label"] += 1
            continue
        location = next(iter(triplets))
        sample.append(
            Observation(
                site, phase, location.x, location.y, _RADII[location.quality], frozenset(labels)
            )
        )
    return sample, dict(missing)


def cut_record(left, right, total, band, axis):
    return {
        "axis": axis,
        "buffer_width_in_grid_cells": band,
        "lower_keys": left.size,
        "upper_keys": right.size,
        "lower_by_phase": left.phase_counts,
        "upper_by_phase": right.phase_counts,
        "excluded_keys": total - left.size - right.size,
    }


def scan(sample, phases, side, origin, method):
    counters = Counter()
    best = None
    best_phase = None
    best_rank = ()
    best_phase_rank = ()
    limiting_edge_pairs = {}
    for axis, axis_name in enumerate(AXES):
        coordinate = (lambda record: record.x) if axis == 0 else (lambda record: record.y)
        projections = []
        columns = set()
        for record in sample:
            value = coordinate(record)
            columns.add((value - origin[axis]) // side)
            radius = record.radius if method == "locqual_radius" else 0
            projections.append((record, value - radius, value + radius))

        lower = {}
        upper = {}
        for column in columns:
            min_value = origin[axis] + column * side
            max_value = min_value + side
            lower[column] = make_core(
                [record for record, _, high in projections if high < max_value], phases
            )
            upper[column] = make_core(
                [record for record, low, _ in projections if low >= min_value], phases
            )

        lower_edges = [column for column in columns if lower[column].size]
        upper_edges = [column for column in columns if upper[column].size]
        if lower_edges and upper_edges and min(lower_edges) < max(upper_edges):
            left_edge, right_edge = lower[min(lower_edges)], upper[max(upper_edges)]
            limiting_edge_pairs[axis_name] = {
                "lower_keys": left_edge.size,
                "upper_keys": right_edge.size,
                "common_site_ids": len(left_edge.sites & right_edge.sites),
                "common_source_labels": len(left_edge.labels & right_edge.labels),
            }

        for a, b in combinations(sorted(columns), 2):
            left, right = lower[a], upper[b]
            if not left.size or not right.size:
                continue
            counters["nonempty_cuts"] += 1
            if left.sites & right.sites or left.labels & right.labels:
                continue
            counters["source_and_site_disjoint_cuts"] += 1
            retained = left.size + right.size
            if retained == len(sample):
                counters["disjoint_without_excluding_a_key"] += 1
            width = b - a - 1
            rank = (min(left.size, right.size), retained, -width)
            if rank > best_rank:
                best = cut_record(left, right, len(sample), width, axis_name)
                best_rank = rank
            worst_phase = min((*left.phase_counts.values(), *right.phase_counts.values()))
            if worst_phase:
                counters["disjoint_with_all_phases_in_both_cores"] += 1
                phase_rank = (worst_phase, *rank)
                if phase_rank > best_phase_rank:
                    best_phase = cut_record(left, right, len(sample), width, axis_name)
                    best_phase_rank = phase_rank

    return {
        **{name: counters[name] for name in (
            "nonempty_cuts",
            "source_and_site_disjoint_cuts",
            "disjoint_without_excluding_a_key",
            "disjoint_with_all_phases_in_both_cores",
        )},
        "best_balanced_total": best,
        "best_balanced_phases": best_phase,
        "exploratory_extreme_core_overlap": limiting_edge_pairs,
    }


def check_fixtures():
    phase = PERIODS[0]
    locations = [(Fraction(value), Fraction(1)) for value in (1, 11, 21)]
    left, middle, right = (
        Observation(index, phase, x, y, 0, frozenset(labels))
        for index, ((x, y), labels) in enumerate(
            zip(locations, ({"main"}, {"main", "alt"}, {"alt"}), strict=True)
        )
    )
    cut = scan((left, middle, right), (phase,), 10, (0, 0), "nominal")
    if cut["source_and_site_disjoint_cuts"] != 1 or cut["best_balanced_total"]["excluded_keys"] != 1:
        raise ValueError("Не воспроизведено исключение ячейки со связующей меткой")
    repeated = Observation(left.site, phase, right.x, right.y, 0, right.labels)
    if scan((left, repeated), (phase,), 10, (0, 0), "nominal")["source_and_site_disjoint_cuts"]:
        raise ValueError("Один SiteID прошёл в оба ядра")
    edge = Observation(left.site, phase, left.x, left.y, 9, left.labels)
    if scan((edge, right), (phase,), 10, (0, 0), "locqual_radius")["nonempty_cuts"]:
        raise ValueError("Диск у границы ошибочно сохранён")


def audit(raw_dir, repo_root):
    check_fixtures()
    csv_data, _, gpkg, manifests = _verified_inputs(repo_root, raw_dir)
    key_audit = _csv_key_audit(_read_csv(csv_data), gpkg)
    rows_by_key = {
        key: values for key, values in key_audit["_csv_rows_by_key"].items() if key[1] in PERIODS
    }
    source_labels, _ = _source_labels(rows_by_key)
    sample, excluded = observed_sample(rows_by_key, source_labels)

    results = []
    for group in (*PERIODS, "all_target_periods"):
        phases = PERIODS if group == "all_target_periods" else (group,)
        subset = [record for record in sample if record.phase in phases]
        for side in _SIZES:
            half = side // 2
            origins = {
                "base": (0, 0),
                "half_x": (half, 0),
                "half_y": (0, half),
                "half_xy": (half, half),
            }
            for origin_name, origin in origins.items():
                occupancy = {
                    _nominal_cell(record.x, record.y, side, origin) for record in subset
                }
                for method in METHODS:
                    cuts = scan(subset, phases, side, origin, method)
                    if (
                        group == "all_target_periods"
                        and method == "nominal"
                        and cuts["disjoint_without_excluding_a_key"]
                    ):
                        raise ValueError("Номинальный разрез противоречит исходной связной компоненте")
                    results.append({
                        "period_group": group,
                        "cell_side_m": side,
                        "grid_origin": origin_name,
                        "uncertainty_method": method,
                        "nominal_occupied_cells": len(occupancy),
                        "eligible_keys": len(subset),
                        **cuts,
                    })
    return {
        "audit": "E09-spatial-cores",
        "protocol_version": "0.1.0",
        "evidence_level": "source and geographical readiness",
        "source_release": manifests["e09"]["release_id"],
        "input_sha256": {
            item["path"]: item["sha256"]
            for manifest in (manifests["e10"], manifests["e09"])
            for item in manifest["files"]
        },
        "catalogue_keys_matched": key_audit["matched_keys"],
        "target_catalogue_keys": len(rows_by_key),
        "eligible_catalogue_keys": len(sample),
        "excluded_before_cut_scan": excluded,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Файл результата JSON")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Локальный снимок SRC-005")
    args = parser.parse_args()
    result = audit(args.raw_dir.resolve(), Path(__file__).resolve().parents[1])
    payload = (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as destination:
        destination.write(payload)
    print(f'E09: {result["eligible_catalogue_keys"]} ключей, SHA-256={hashlib.sha256(payload).hexdigest()}')


if __name__ == "__main__":
    main()
