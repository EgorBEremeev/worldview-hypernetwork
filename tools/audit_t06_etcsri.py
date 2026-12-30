"""Сверка выпуска ETCSRI с T04 и подготовка пробных пакетов разметки."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from t06_annotation import CODEBOOK_ID, create_packet

ARTIFACT_ID = re.compile(r"\bP[0-9]{6}\b")
WITNESS_PROBES = {
    "Q000985": "calibration",
    "Q001876": "calibration",
    "Q001906": "holdout",
    "Q004990": "holdout",
}
PROJECT_URL = "https://oracc.museum.upenn.edu/etcsri"


def _artifact_ids(value):
    return set(ARTIFACT_ID.findall(value)) if isinstance(value, str) else set()


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _oracc_identifiers(path):
    records, artifacts = set(), {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["source_id"] != "SRC-008":
                raise ValueError("ожидается staging SRC-008")
            identifier = row["source_record_id"]
            if identifier in records:
                raise ValueError(f"SRC-008: повтор идентификатора {identifier}")
            records.add(identifier)
            native = row["native"]
            record_artifacts = _artifact_ids(identifier) | _artifact_ids(native.get("id_text"))
            for artifact in record_artifacts:
                artifacts.setdefault(artifact, set()).add(native.get("genre") or "unknown")
    return records, artifacts


def _lines(nodes):
    for node in nodes:
        if node.get("type") == "line-start":
            yield {"ref": node["ref"], "label": node["label"]}
        for key in ("cdl", "chunks"):
            if key in node:
                yield from _lines(node[key])


def _witness_ids(value):
    return {
        reference[5:] for reference in value.get("has-witness", [])
        if reference.startswith("cdli:") and ARTIFACT_ID.fullmatch(reference[5:])
    }


def _link_audit(links, oracc_genres):
    oracc_ids = set(oracc_genres)
    overlaps = {
        record: sorted(ids & oracc_ids) for record, ids in links.items() if ids & oracc_ids
    }
    shared = {pid for ids in overlaps.values() for pid in ids}
    genres = Counter(genre for pid in shared for genre in oracc_genres[pid])
    return {
        "records_with_p_ids": sum(bool(ids) for ids in links.values()),
        "distinct_p_ids": len(set().union(*links.values())),
        "exact_q_to_p_links": sum(map(len, links.values())),
        "shared_records": len(overlaps),
        "shared_artifacts_by_record": overlaps,
        "shared_distinct_p_ids": len(shared),
        "shared_p_ids_by_t04_native_genre": dict(sorted(genres.items())),
        "records_with_shared_t04_administrative_p_ids": sum(
            any("Administrative" in oracc_genres[pid] for pid in ids) for ids in overlaps.values()
        ),
    }


def _dump(path, value):
    with path.open("xb") as stream:
        stream.write((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def audit(archive_path, oracc_path, out):
    oracc_records, oracc_genres = _oracc_identifiers(oracc_path)
    digest = _sha(archive_path)
    with ZipFile(archive_path) as archive:
        metadata = json.loads(archive.read("etcsri/metadata.json"))
        catalogue = json.loads(archive.read("etcsri/catalogue.json"))["members"]
        if metadata["project"] != "etcsri":
            raise ValueError("ожидается выпуск ETCSRI")
        corpus = {
            Path(name).stem for name in archive.namelist()
            if name.startswith("etcsri/corpusjson/") and name.endswith(".json")
        }
        ur3 = {key: member for key, member in catalogue.items() if member.get("period") == "Ur III"}
        catalogue_links = {
            key: _artifact_ids(member.get("cdli_id_numbers")) for key, member in ur3.items()
        }
        witness_links = {
            key: _witness_ids(metadata["witnesses"].get(key, {})) for key in ur3
        }
        link_views = {
            "catalogue_cdli_id_numbers": _link_audit(catalogue_links, oracc_genres),
            "metadata_has_witness": _link_audit(witness_links, oracc_genres),
        }
        ur3_with_lines = 0
        for key in sorted(ur3.keys() & corpus):
            document = json.loads(archive.read(f"etcsri/corpusjson/{key}.json"))
            ur3_with_lines += document["textid"] == key and any(_lines(document["cdl"]))

        probe_report, units, artifact_splits = {}, [], {}
        for identifier, split in WITNESS_PROBES.items():
            row = ur3[identifier]
            p_ids = sorted(catalogue_links[identifier] | witness_links[identifier])
            for artifact in p_ids:
                if artifact_splits.setdefault(artifact, split) != split:
                    raise ValueError(f"пробный split разделяет экземпляр {artifact}")
            document = json.loads(archive.read(f"etcsri/corpusjson/{identifier}.json"))
            lines = list(_lines(document["cdl"]))
            if document["textid"] != identifier or not lines:
                raise ValueError(f"нет устойчивых построчных локаторов: {identifier}")
            locator = f"{lines[0]['ref']} – {lines[-1]['ref']}"
            units.append({
                "unit_id": identifier,
                "family_id": row["rime_no"],
                "split": split,
                "evidence": {
                    "release_id": f"ETCSRI {metadata['UTC-timestamp']}Z / {digest}",
                    "record_id": identifier,
                    "locator": locator,
                    "edition": row["primary_publication"],
                    "language": row["language"],
                    "genre": row["genre"],
                    "date_status": "Ur III, каталоговая периодизация. Абсолютный интервал не установлен.",
                    "place_status": f"{row['provenience']}, нативная метка каталога.",
                    "source_url": f"{PROJECT_URL}/{identifier}",
                },
            })
            probe_report[identifier] = {
                "place": row["provenience"],
                "edition": row["primary_publication"],
                "lines": len(lines),
                "first_line": lines[0],
                "last_line": lines[-1],
                "catalogue_p_ids": sorted(catalogue_links[identifier]),
                "witness_p_ids": sorted(witness_links[identifier]),
                "p_ids_in_t04": [pid for pid in p_ids if pid in oracc_genres],
            }

    observations = {
        "status": "source_audit_and_packet_preflight",
        "etcsri_sha256": digest,
        "etcsri_release_timestamp_utc": metadata["UTC-timestamp"],
        "etcsri_license_url": metadata["license-url"],
        "t04_staging_sha256": _sha(oracc_path),
        "catalogue_records": len(catalogue),
        "corpus_documents": len(corpus),
        "ur_iii_records": len(ur3),
        "ur_iii_corpus_documents": len(ur3.keys() & corpus),
        "ur_iii_corpus_documents_with_lines": ur3_with_lines,
        "ur_iii_native_places": dict(Counter(row.get("provenience") or "unknown" for row in ur3.values())),
        "ur_iii_genres": dict(Counter(row.get("genre") or "unknown" for row in ur3.values())),
        "t04_records": len(oracc_records),
        "t04_distinct_p_ids": len(oracc_genres),
        "shared_direct_ur_iii_records": sorted(ur3.keys() & oracc_records),
        "p_link_views": link_views,
        "ur_iii_records_with_differing_p_id_sets": sum(
            catalogue_links[key] != witness_links[key] for key in ur3
        ),
        "probes": probe_report,
    }
    out.mkdir(exist_ok=False)
    frame = out / "frame.json"
    _dump(frame, {"codebook_id": CODEBOOK_ID, "scope": "engineering_preflight_only", "units": units})
    _dump(out / "audit.json", observations)
    for split in ("calibration", "holdout"):
        create_packet(frame, split, out / split)
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--t04", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    audit(args.archive, args.t04, args.out)
    print(args.out)


if __name__ == "__main__":
    main()
