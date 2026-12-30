"""Сверить пригодность групп свидетельств при двух правилах связи ETCSRI и T04."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from audit_t06_etcsri import artifact_ids, oracc_identifiers, witness_ids

TARGET_PLACES = ("Ur", "Girsu", "Lagash", "Umma", "Nippur")


def families(members, p_ids):
    parent = {key: key for key in members}
    links = defaultdict(list)

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for key, row in members.items():
        for pid in sorted(p_ids[key]):
            links["cdli", pid].append(key)
        if row.get("rime_no"):
            links["rime", row["rime_no"]].append(key)
    for linked in links.values():
        for key in linked[1:]:
            first, second = sorted((root(linked[0]), root(key)))
            parent[second] = first
    groups = defaultdict(list)
    for key in sorted(members):
        groups[root(key)].append(key)
    return dict(sorted(groups.items()))


def coverage(groups, members, texts, p_ids, used_by_t04):
    counts = Counter(shared_family=0, missing_support=0, unresolved_candidate=0)
    places = Counter()
    families_by_place = defaultdict(set)
    overlaps = {}
    for family, members_in_family in groups.items():
        matched = set().union(*(p_ids[key] for key in members_in_family)) & used_by_t04
        if matched:
            overlaps[family] = sorted(matched)
            counts["shared_family"] += len(members_in_family)
            continue
        for key in members_in_family:
            if key not in texts or not p_ids[key] or not members[key].get("rime_no"):
                counts["missing_support"] += 1
            else:
                counts["unresolved_candidate"] += 1
                place = members[key].get("provenience")
                places[place] += 1
                families_by_place[place].add(family)
    return {
        "counts": dict(counts),
        "unresolved_candidates_by_target_place": {place: places[place] for place in TARGET_PLACES},
        "unresolved_candidate_families_by_target_place": {
            place: len(families_by_place[place]) for place in TARGET_PLACES
        },
        "overlapping_families": overlaps,
    }


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit(archive_path, oracc_path):
    with ZipFile(archive_path) as archive:
        catalogue = json.loads(archive.read("etcsri/catalogue.json"))["members"]
        metadata = json.loads(archive.read("etcsri/metadata.json"))
        if metadata["project"] != "etcsri":
            raise ValueError("ожидается выпуск ETCSRI")
        texts = {
            Path(name).stem for name in archive.namelist()
            if name.startswith("etcsri/corpusjson/") and name.endswith(".json")
        }
    members = {key: row for key, row in catalogue.items() if row.get("period") == "Ur III"}
    if not members:
        raise ValueError("нет записей Ур III для сверки")
    _, oracc_genres = oracc_identifiers(oracc_path)
    exposures = {
        "administrative": {pid for pid, genres in oracc_genres.items() if "Administrative" in genres},
        "all_t04": set(oracc_genres),
    }
    witnesses = {key: witness_ids(metadata["witnesses"].get(key, {})) for key in members}
    witness_and_reference = {
        key: witnesses[key] | artifact_ids(row.get("cdli_id_numbers")) for key, row in members.items()
    }
    scenarios = {}
    for name, ids in (("typed_witnesses", witnesses), ("witnesses_and_catalogue_references", witness_and_reference)):
        groups = families(members, ids)
        scenarios[name] = {
            "families": groups,
            "family_count": len(groups),
            "largest_family": max(map(len, groups.values())),
            "exposures": {
                key: coverage(groups, members, texts, ids, p) for key, p in exposures.items()
            },
        }
    return {
        "experiment": "E08",
        "scope": "T07_sources_only",
        "etcsri_sha256": _sha(archive_path),
        "t04_staging_sha256": _sha(oracc_path),
        "ur_iii_records": len(members),
        "scenarios": scenarios,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--t04", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.archive, args.t04)
    encoded = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    with args.out.open("xb") as stream:
        stream.write(encoded)
    print(hashlib.sha256(encoded).hexdigest())


if __name__ == "__main__":
    main()
