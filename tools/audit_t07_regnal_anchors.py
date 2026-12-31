"""Проверить нативные регнальные опоры T07 без переноса дат между Q."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

from audit_t06_etcsri import ARTIFACT_ID, artifact_ids, witness_ids
from audit_t07_source_families import TARGET_PLACES, families

YEAR_BOUNDS = {"SH": 48, "AS": 9, "SS": 9, "IS": 24}
SIMPLE_YEAR = re.compile(r"(SH|AS|SS|IS)([0-9]{2})")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def simple_year(value):
    """Разобрать только первый компонент строгой трёхчастной формы T05."""
    if not isinstance(value, str):
        return None
    parts = value.split(" - ")
    if len(parts) != 3:
        return None
    match = SIMPLE_YEAR.fullmatch(parts[0].strip())
    if not match:
        return None
    reign, number = match.group(1), int(match.group(2))
    if not 1 <= number <= YEAR_BOUNDS[reign]:
        return None
    return f"{reign}{number:02d}"


def typed_source_pid(record_id):
    """Вернуть P-ID только при точном совпадении нативного ключа SRC-008."""
    return record_id if isinstance(record_id, str) and ARTIFACT_ID.fullmatch(record_id) else None


def t04_indexes(path):
    """Одним проходом собрать алиасы экспозиции и отдельные точные P-даты."""
    records, exposure_genres = set(), defaultdict(set)
    by_pid = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["source_id"] != "SRC-008":
                raise ValueError("ожидается staging SRC-008")
            record_id = row["source_record_id"]
            if record_id in records:
                raise ValueError(f"SRC-008: повтор идентификатора {record_id}")
            records.add(record_id)
            native = row["native"]
            exposure_pids = artifact_ids(record_id) | artifact_ids(native.get("id_text"))
            for pid in exposure_pids:
                exposure_genres[pid].add(native.get("genre") or "unknown")
            typed_pid = typed_source_pid(record_id)
            if typed_pid:
                by_pid[typed_pid].append({
                    "period": native.get("period"),
                    "genre": native.get("genre"),
                    "place": native.get("provenience"),
                    "label": simple_year(native.get("date_of_origin")),
                })
    return records, exposure_genres, by_pid


def _anchor_rows(q_place, q_witnesses, by_pid):
    rows = [row for pid in sorted(q_witnesses) for row in by_pid.get(pid, ()) if row["period"] == "Ur III"]
    valid = [row for row in rows if row["label"] is not None]
    matching = [row for row in valid if q_place and row["place"] and row["place"] == q_place]
    return rows, valid, matching


def _family_pair_max(place_families_by_label):
    by_reign = defaultdict(lambda: defaultdict(set))
    for label, family_ids in place_families_by_label.items():
        by_reign[label[:2]][label].update(family_ids)
    best = {"distinct_family_pairs": 0, "reign": None, "labels": []}
    for reign, labels in sorted(by_reign.items()):
        for first, second in combinations(sorted(labels), 2):
            pairs = {
                tuple(sorted((left, right)))
                for left in labels[first] for right in labels[second] if left != right
            }
            if len(pairs) > best["distinct_family_pairs"]:
                best = {"distinct_family_pairs": len(pairs), "reign": reign, "labels": [first, second]}
    return best


def _is_joint_exclusion(year_labels, has_filled_place_disagreement):
    return len(year_labels) > 1 and has_filled_place_disagreement


def _is_strict_exclusion(year_labels, has_filled_place_disagreement):
    return len(year_labels) > 1 or has_filled_place_disagreement


def _toy_exact():
    """Проверить точный P, alias-only, нативное место и консервативный фильтр."""
    alias_record = {"source_record_id": "SRC-Q0001", "native": {"id_text": "P000001", "genre": "Administrative"}}
    alias_exposure = artifact_ids(alias_record["source_record_id"]) | artifact_ids(alias_record["native"]["id_text"])
    alias_dating_pid = typed_source_pid(alias_record["source_record_id"])
    exact_record = {"source_record_id": "P000002", "native": {"id_text": "P000001", "genre": "Non-Administrative"}}
    exact_dating_pid = typed_source_pid(exact_record["source_record_id"])
    t04 = {"P000002": [{"period": "Ur III", "genre": "Non-Administrative", "place": "Ur", "label": simple_year("SH01 - 01 - 00")} ]}
    direct = _anchor_rows("Ur", {"P000002"}, t04)[2]
    indirect = _anchor_rows("Ur", {"P000001"}, t04)[2]
    joint_excluded = _is_joint_exclusion({"SH01", "SH02"}, True)
    strict_year_only = _is_strict_exclusion({"SH01", "SH02"}, False)
    strict_place_only = _is_strict_exclusion({"SH01"}, True)
    empty_place_match = bool(_anchor_rows("", {"P000002"}, {"P000002": [{"period": "Ur III", "place": "", "label": "SH01"} ]})[2])
    observed = {
        "SH01_accepted": simple_year("SH01 - 01 - 00") == "SH01",
        "AS00_rejected": simple_year("AS00 - 01 - 00") is None,
        "alias_only_enters_exposure": "P000001" in alias_exposure,
        "alias_only_cannot_date": alias_dating_pid is None and not _anchor_rows("Ur", {"P000001"}, t04)[1],
        "exact_native_key_dates_same_q": exact_dating_pid == "P000002" and len(direct) == 1,
        "alias_does_not_supply_date": len(indirect) == 0,
        "joint_filter_excludes_family_with_both_flags": joint_excluded,
        "strict_filter_excludes_family_with_multiple_years_only": strict_year_only,
        "strict_filter_excludes_family_with_place_conflict_only": strict_place_only,
        "empty_native_places_never_match": not empty_place_match,
    }
    if not all(observed.values()):
        raise AssertionError(f"toy exact не пройден: {observed}")
    return observed


def audit(archive_path, t04_path):
    with ZipFile(archive_path) as archive:
        catalogue = json.loads(archive.read("etcsri/catalogue.json"))["members"]
        metadata = json.loads(archive.read("etcsri/metadata.json"))
        if metadata["project"] != "etcsri":
            raise ValueError("ожидается выпуск ETCSRI")
        corpus = {
            Path(name).stem for name in archive.namelist()
            if name.startswith("etcsri/corpusjson/") and name.endswith(".json")
        }
    members = {key: row for key, row in catalogue.items() if row.get("period") == "Ur III"}
    if not members:
        raise ValueError("нет записей Ур III для сверки")
    t04_records, t04_genres, by_pid = t04_indexes(t04_path)
    if not t04_records:
        raise ValueError("T04 не содержит строк")
    exposures = {
        "administrative": {pid for pid, genres in t04_genres.items() if "Administrative" in genres},
        "all_t04": set(t04_genres),
    }
    witnesses = {key: witness_ids(metadata["witnesses"].get(key, {})) for key in members}
    broad = {key: witnesses[key] | artifact_ids(row.get("cdli_id_numbers")) for key, row in members.items()}
    scenarios = {}
    for grouping, grouping_pids in (("typed_witnesses", witnesses), ("witnesses_and_catalogue_references", broad)):
        groups = families(members, grouping_pids)
        scenarios[grouping] = {"family_count": len(groups), "exposures": {}}
        for channel, exposed in exposures.items():
            shared_families = {
                family for family, q_ids in groups.items()
                if set().union(*(grouping_pids[q] for q in q_ids)) & exposed
            }
            eligible = []
            no_support = 0
            for family, q_ids in groups.items():
                if family in shared_families:
                    continue
                for q_id in q_ids:
                    if q_id not in corpus or not grouping_pids[q_id] or not members[q_id].get("rime_no"):
                        no_support += 1
                        continue
                    eligible.append((family, q_id))
            q_label_sets = defaultdict(set)
            q_any_year = set()
            q_matching = set()
            q_place_disagreement = set()
            q_unknown_t04_place = set()
            unknown_t04_place_rows = 0
            family_matching = defaultdict(set)
            place_label_families = {place: defaultdict(set) for place in TARGET_PLACES}
            direct_p_matches = 0
            date_row_count = 0
            match_row_count = 0
            for family, q_id in eligible:
                q_place = members[q_id].get("provenience")
                direct_pids = witnesses[q_id]
                direct_p_matches += len(direct_pids & by_pid.keys())
                rows, dated, matching = _anchor_rows(q_place, direct_pids, by_pid)
                date_row_count += len(dated)
                match_row_count += len(matching)
                q_label_sets[q_id].update(row["label"] for row in dated)
                if dated:
                    q_any_year.add(q_id)
                if matching:
                    q_matching.add(q_id)
                    family_matching[family].add(q_id)
                    for row in matching:
                        if q_place in place_label_families and row["label"]:
                            place_label_families[q_place][row["label"]].add(family)
                unknown_rows = [row for row in dated if not row["place"]]
                if unknown_rows:
                    q_unknown_t04_place.add(q_id)
                    unknown_t04_place_rows += len(unknown_rows)
                if any(row["label"] and q_place and row["place"] and row["place"] != q_place for row in dated):
                    q_place_disagreement.add(q_id)
            multi_year_q = {q for q, labels in q_label_sets.items() if len(labels) > 1}
            multi_year_families = {
                family for family, q_ids in groups.items()
                if any(q in q_label_sets and len(q_label_sets[q]) > 1 for q in q_ids)
                or len(set().union(*(q_label_sets.get(q, set()) for q in q_ids))) > 1
            }
            family_disagreements = {
                family for family, q_ids in groups.items() if any(q in q_place_disagreement for q in q_ids)
            }
            joint_excluded = multi_year_families & family_disagreements
            strict_excluded = multi_year_families | family_disagreements
            joint_labels = {place: defaultdict(set) for place in TARGET_PLACES}
            strict_labels = {place: defaultdict(set) for place in TARGET_PLACES}
            for place, labels in place_label_families.items():
                for label, family_ids in labels.items():
                    joint_labels[place][label].update(family_ids - joint_excluded)
                    strict_labels[place][label].update(family_ids - strict_excluded)

            def place_summary(source):
                report = {}
                for place in TARGET_PLACES:
                    labels = source[place]
                    family_ids = set().union(*labels.values()) if labels else set()
                    report[place] = {
                        "native_year_labels_family_counts": {label: len(fams) for label, fams in sorted(labels.items()) if fams},
                        "unique_families": len(family_ids),
                        "max_pair_same_reign": _family_pair_max(labels),
                    }
                return report

            missing_q_place = {q for _, q in eligible if not members[q].get("provenience")}
            q_with_mismatch = set(q_place_disagreement)
            family_mismatch = family_disagreements
            multi_year_family_ids = multi_year_families
            q_unknown_native_place_families = {
                family for family, q_ids in groups.items() if any(q in missing_q_place for q in q_ids)
            }
            q_unknown_t04_place_families = {
                family for family, q_ids in groups.items() if any(q in q_unknown_t04_place for q in q_ids)
            }
            scenarios[grouping]["exposures"][channel] = {
                "shared_families_excluded": len(shared_families),
                "eligible_q_candidates": len(eligible),
                "eligible_families": len({family for family, _ in eligible}),
                "q_candidates_without_minimum_family_support": no_support,
                "q_with_explicit_typed_p_in_t04": sum(bool(witnesses[q] & by_pid.keys()) for _, q in eligible),
                "direct_q_p_matches_to_t04": direct_p_matches,
                "q_with_simple_year_on_direct_t04_p": len(q_any_year),
                "q_with_matching_native_place": len(q_matching),
                "families_with_matching_native_place": len(family_matching),
                "dated_t04_rows_on_direct_q_p": date_row_count,
                "matching_t04_rows_on_direct_q_p": match_row_count,
                "q_with_multiple_simple_year_labels": len(multi_year_q),
                "families_with_multiple_simple_year_labels": len(multi_year_family_ids),
                "q_with_filled_native_place_disagreement": len(q_with_mismatch),
                "families_with_filled_native_place_disagreement": len(family_mismatch),
                "q_with_unknown_or_empty_native_place": len(missing_q_place),
                "families_with_unknown_or_empty_native_place": len(q_unknown_native_place_families),
                "q_with_date_backed_unknown_or_empty_t04_place": len(q_unknown_t04_place),
                "families_with_date_backed_unknown_or_empty_t04_place": len(q_unknown_t04_place_families),
                "dated_t04_rows_with_unknown_or_empty_place": unknown_t04_place_rows,
                "joint_excluded_families_multi_year_and_place_disagreement": len(joint_excluded),
                "strict_excluded_families_multi_year_or_place_disagreement": len(strict_excluded),
                "target_places_top_bound": place_summary(place_label_families),
                "target_places_joint": place_summary(joint_labels),
                "target_places_strict": place_summary(strict_labels),
            }
    return {
        "audit": "T07_regnal_anchors",
        "scope": "Ur III ETCSRI; exact typed has-witness P to T04 P; no dates propagated across Q or family",
        "inputs": {
            "etcsri_basename": archive_path.name,
            "etcsri_sha256": sha256(archive_path),
            "t04_basename": t04_path.name,
            "t04_sha256": sha256(t04_path),
            "t04_records": len(t04_records),
            "t04_exact_p_ids": len(by_pid),
            "t04_exposure_p_ids_including_aliases": len(t04_genres),
        },
        "rule": {
            "date_field": "date_of_origin",
            "accepted_period": "Ur III",
            "year_parser": "T05 strict three-part form; first component only; SH 01-48, AS 01-09, SS 01-09, IS 01-24",
            "place_match": "exact equality of native ETCSRI provenience and T04 provenience",
            "absolute_dates_assigned": False,
            "date_scope_note": "Lexical parsing is applied to Ur III records of any genre; channel exposure is separately administrative or all T04.",
        },
        "scenarios": scenarios,
        "toy_exact": _toy_exact(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--t04", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.archive, args.t04)
    encoded = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "audit.json").open("xb") as stream:
        stream.write(encoded)
    print(hashlib.sha256(encoded).hexdigest())


if __name__ == "__main__":
    main()
