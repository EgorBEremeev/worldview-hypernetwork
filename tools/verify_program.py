#!/usr/bin/env python3
"""Verify program/ARD/source/work contracts. No raw-data access or scientific validation."""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path, PurePosixPath

from worldview.schemas import load_document, validate_registry

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "docs/program/program-manifest.yaml"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def resolve(root, path):
    require(isinstance(path, str) and path and "\\" not in path, f"invalid relative path: {path!r}")
    p = PurePosixPath(path)
    require(not p.is_absolute() and all(x not in {"", ".", ".."} for x in path.split("/")),
            f"unsafe relative path: {path}")
    result = root / path
    require(result.resolve().is_relative_to(root.resolve()) and result.is_file(), f"missing path: {path}")
    return result


def checked_bytes(root, record, size_key="size_bytes"):
    p = resolve(root, record["path"])
    b = p.read_bytes()
    require(len(b) == record[size_key] and hashlib.sha256(b).hexdigest() == record["sha256"],
            f"size or SHA-256 mismatch: {record['path']}")
    return p


def unique(items, label):
    require(len(set(items)) == len(items), f"duplicates: {label}")
    return set(items)


def verify(root=ROOT):
    root = Path(root)
    m = load_document(resolve(root, MANIFEST))
    require(m["schema_version"] == "1.0", "program manifest schema")
    resolve(root, m["decision"])
    baseline = load_document(checked_bytes(root, m["baseline"]))
    baseline_paths = {a["path"] for a in baseline["artifacts"]}
    for a in baseline["artifacts"]:
        checked_bytes(root, a)
    for name in m["shared"].values():
        resolve(root, name)

    directions = m["directions"]
    active = {}
    owners = {}
    paths = []
    histories = 0
    original_paths = None
    ids_by_direction = {}
    for direction, spec in directions.items():
        versions = spec["versions"]
        latest = spec["active_version"]
        require(latest in versions, f"active version missing: {direction}")
        require([v for v, r in versions.items() if r["state"] == "active"] == [latest],
                f"exactly one active version required: {direction}")
        for v, record in versions.items():
            histories += 1
            require(set(record["artifacts"]) == {"theory", "technical", "registry"}, f"missing artifacts: {direction}/{v}")
            artifacts = {k: checked_bytes(root, a) for k, a in record["artifacts"].items()}
            paths.extend(a["path"] for a in record["artifacts"].values())
            reg = load_document(artifacts["registry"])
            validate_registry(reg)
            require(reg["program_version"] == v, f"wrong registry version: {direction}/{v}")
            require(reg.get("direction", direction) == direction, f"wrong registry direction: {direction}/{v}")
            require(reg.get("registry_path", record["artifacts"]["registry"]["path"]) == record["artifacts"]["registry"]["path"],
                    f"wrong registry path: {direction}/{v}")
            for key in ("theory", "technical"):
                require(reg["documents"][key] == artifacts[key].name, f"registry document mismatch: {direction}/{v}/{key}")
            for key in ("hypotheses", "experiments"):
                require([x["id"] for x in reg[key]] == record[key], f"declared IDs differ: {direction}/{v}/{key}")
            if direction == "individual-interactions" and v == "1.0":
                original_paths = set(a["path"] for a in record["artifacts"].values())
            prior = record.get("supersedes")
            if prior is not None:
                require(prior in versions and prior != v, f"unknown predecessor: {direction}/{v}")
                for key in ("hypotheses", "experiments"):
                    require(set(versions[prior][key]) <= set(record[key]), f"retired identifiers not preserved: {direction}/{v}/{key}")
            if v == latest:
                active[direction] = reg
                ids_by_direction[direction] = set()
                for key in ("hypotheses", "experiments"):
                    for item in reg[key]:
                        ident = item["id"]
                        require(ident not in owners, f"globally duplicated ID {ident}")
                        owners[ident] = (direction, key, item)
                        ids_by_direction[direction].add(ident)
    unique(paths, "versioned artifact paths")
    require(original_paths == baseline_paths, "original baseline not fully preserved in program manifest")
    for direction, reg in active.items():
        for key in ("hypotheses", "experiments"):
            cross = "cross_direction_" + key
            for item in reg[key]:
                for ident in item.get(cross, []):
                    require(ident in owners and owners[ident][:2] != (direction, key) and owners[ident][1] == key,
                            f"broken cross-direction link {item['id']} -> {ident}")

    ard = load_document(resolve(root, m["shared"]["ard"]))
    raw = {}
    for source, record in ard["sources"].items():
        if "sha256" in record:
            raw[source] = checked_bytes(root, record, "bytes").read_text(encoding="utf-8").splitlines()
        else:
            resolve(root, record["path"])
    reqs = {r["id"]: r for r in ard["requirements"]}
    require(len(reqs) == len(ard["requirements"]), "duplicate ARD ID")
    for ident, r in reqs.items():
        require(re.fullmatch(r"ARD-\d{3,}", ident) and r["requirement"] and r["acceptance"], f"invalid ARD entry {ident}")
        require(set(r["directions"]) <= set(directions) and r["directions"], f"invalid ARD direction {ident}")
        require(r["sources"], f"missing ARD sources {ident}")
        for ref in r["sources"]:
            src = ref["source"]
            require(src in ard["sources"], f"unknown ARD source {src}")
            if "replica" in ref:
                lines = raw[src]
                lo, hi = ref["lines"]
                require(type(lo) is int and type(hi) is int and 1 <= lo <= hi <= len(lines)
                        and lines[lo-1].strip() == f"### Реплика {ref['replica']}", f"invalid ARD locator {ident}/{src}")
                # Include exactly the original replica section, through its last line.
                following = next((i for i in range(lo, len(lines)) if re.match(r"^#{1,3} ", lines[i])), len(lines))
                require(hi == following, f"ARD locator boundaries changed: {ident}/{src}")
        for key in ("hypotheses", "experiments"):
            for rid in r[key]:
                require(rid in owners and owners[rid][1] == key and owners[rid][0] in r["directions"],
                        f"unresolved ARD trace {ident} -> {rid}")
                require(ident in owners[rid][2].get("ard_refs", []), f"missing reverse ARD trace {rid} -> {ident}")
    for rid, (direction, key, item) in owners.items():
        refs = item.get("ard_refs", [])
        require(refs and len(refs) == len(set(refs)), f"missing/duplicate ARD refs: {rid}")
        for ident in refs:
            require(ident in reqs and rid in reqs[ident][key] and direction in reqs[ident]["directions"],
                    f"unresolved registry trace {rid} -> {ident}")

    catalog = load_document(resolve(root, m["shared"]["source_catalog"]))
    entries = catalog["entries"]
    unique([e["id"] for e in entries], "source ids")
    indexed = []
    for e in entries:
        require(set(e["directions"]) <= set(directions) and e["directions"], f"unknown source directions: {e['id']}")
        require(e["family"] and e["rights"] and e["limits"], f"incomplete source entry: {e['id']}")
        if e["kind"] == "dataset_manifest":
            path = e["manifest"]
            d = load_document(resolve(root, path))
            require(d.get("source_id", e["id"]) == e["id"], f"dataset source ID mismatch: {e['id']}")
            indexed.append(path)
        if e.get("report"):
            resolve(root, e["report"])
        if "artifact" in e:
            checked_bytes(root, e["artifact"])
    existing_manifests = {p.relative_to(root).as_posix() for p in (root/"data/manifests").iterdir()
                          if p.is_file() and p.suffix in {".json", ".yaml", ".yml"}}
    require(unique(indexed, "data manifest pointers") == existing_manifests, "catalog does not index all data manifests")

    status = load_document(resolve(root, m["shared"]["work_status"]))
    require(status["schema_version"] == "2.0" and set(status["directions"]) == set(directions), "work status directions/schema mismatch")
    require(status["program_manifest"] == MANIFEST, "status program manifest mismatch")
    for direction, entry in status["directions"].items():
        version = directions[direction]["active_version"]
        require(entry["program_version"] == version
                and entry["registry"] == directions[direction]["versions"][version]["artifacts"]["registry"]["path"],
                f"work status version mismatch: {direction}")
        require(entry["status"] == "active" and entry["next_fronts"], f"inactive or empty direction: {direction}")
        tasks = {Path(f["task"]).stem.removeprefix("TASK-") for f in entry["next_fronts"] if f.get("task")}
        for f in entry["next_fronts"]:
            if f.get("task"):
                resolve(root, f["task"])
            for p in f.get("related", []):
                resolve(root, p)
            for dep in f.get("depends_on", []):
                require(dep in tasks, f"unknown work-front dependency {dep}")
    return {"versions": histories, "artifacts": len(paths), "active_directions": len(active),
            "hypotheses": sum(len(r["hypotheses"]) for r in active.values()),
            "experiments": sum(len(r["experiments"]) for r in active.values()),
            "ard_requirements": len(reqs), "sources": len(entries), "data_manifests": len(indexed)}


def main():
    try:
        counts = verify()
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print("PASS: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
