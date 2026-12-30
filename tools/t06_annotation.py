"""Local blind packet preparation and agreement statistics for T06."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


CODEBOOK_ID = "T06-W-pilot-v0.1.0"
SPLITS = ("calibration", "holdout")
BLOCKS = ("W-POL", "W-RES")
STATUSES = (
    "present",
    "absent_in_explicit_scope",
    "ambiguous",
    "unknown",
    "not_applicable",
    "not_sampled",
)
EXCLUDED = frozenset(("not_applicable", "not_sampled"))
EVIDENCE_FIELDS = (
    "release_id",
    "record_id",
    "locator",
    "edition",
    "language",
    "genre",
    "date_status",
    "place_status",
    "source_url",
)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant {value!r}")


def _read_json(path):
    raw = path.read_bytes()
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_invalid_constant,
        )
        return _object(value, "root"), hashlib.sha256(raw).hexdigest()
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def _json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _write_new(path, content):
    payload = content.encode("utf-8")
    with path.open("xb") as stream:
        stream.write(payload)


def _object(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    return value


def _array(value, field):
    if not isinstance(value, list):
        raise ValueError(f"{field} must be an array")
    return value


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _validate_codebook(value):
    if value.get("codebook_id") != CODEBOOK_ID:
        raise ValueError(f"codebook_id must be {CODEBOOK_ID}")


def _public_evidence(value):
    evidence = _object(value, "evidence")
    projection = {field: _text(evidence.get(field), f"evidence.{field}") for field in EVIDENCE_FIELDS}
    if "context" in evidence:
        if not isinstance(evidence["context"], str):
            raise ValueError("evidence.context must be a string when supplied")
        projection["context"] = evidence["context"]
    return projection


def create_packet(frame_path: Path, split: str, output_dir: Path) -> None:
    frame, frame_hash = _read_json(frame_path)
    _validate_codebook(frame)
    if split not in SPLITS:
        raise ValueError(f"invalid split {split!r}")

    seen_units = set()
    family_splits = {}
    units = []
    for value in _array(frame.get("units"), "units"):
        row = _object(value, "unit")
        unit_id = _text(row.get("unit_id"), "unit_id")
        if unit_id in seen_units:
            raise ValueError(f"duplicate unit_id {unit_id!r}")
        seen_units.add(unit_id)
        family_id = _text(row.get("family_id"), "family_id")
        row_split = row.get("split")
        if row_split not in SPLITS:
            raise ValueError(f"invalid split for unit {unit_id!r}")
        if family_splits.setdefault(family_id, row_split) != row_split:
            raise ValueError(f"family {family_id!r} occurs in both splits")
        evidence = _public_evidence(row.get("evidence"))
        if row_split == split:
            units.append({"unit_id": unit_id, "evidence": evidence})

    if not units:
        raise ValueError(f"no units in split {split!r}")

    packet_text = _json_text({
        "codebook_id": CODEBOOK_ID,
        "frame_sha256": frame_hash,
        "split": split,
        "blocks": BLOCKS,
        "units": units,
    })
    template_text = _json_text({
        "packet_sha256": hashlib.sha256(packet_text.encode("utf-8")).hexdigest(),
        "annotator_id": "",
        "ratings": [
            {
                "unit_id": row["unit_id"],
                "block": block,
                "status": "",
                "basis": "",
                "locator": "",
                "explicit_scope": "",
                "alternatives": [],
            }
            for row in units
            for block in BLOCKS
        ],
    })
    output_dir.mkdir(exist_ok=False)
    _write_new(output_dir / "packet.json", packet_text)
    _write_new(output_dir / "template.json", template_text)


def _packet_pairs(packet):
    _validate_codebook(packet)
    if packet.get("split") not in SPLITS or packet.get("blocks") != list(BLOCKS):
        raise ValueError("invalid packet split or blocks")
    frame_hash = packet.get("frame_sha256")
    if (
        not isinstance(frame_hash, str)
        or len(frame_hash) != 64
        or any(char not in "0123456789abcdef" for char in frame_hash)
    ):
        raise ValueError("invalid packet frame_sha256")
    if set(packet) != {"codebook_id", "frame_sha256", "split", "blocks", "units"}:
        raise ValueError("unexpected packet fields")

    unit_ids = set()
    for value in _array(packet.get("units"), "units"):
        row = _object(value, "unit")
        unit_id = _text(row.get("unit_id"), "unit_id")
        if unit_id in unit_ids:
            raise ValueError(f"duplicate packet unit_id {unit_id!r}")
        evidence = _public_evidence(row.get("evidence"))
        if set(row) != {"unit_id", "evidence"} or evidence != row["evidence"]:
            raise ValueError(f"unexpected packet fields for unit {unit_id!r}")
        unit_ids.add(unit_id)
    if not unit_ids:
        raise ValueError("packet has no units")
    return {(unit_id, block) for unit_id in unit_ids for block in BLOCKS}


def _read_ratings(path, packet_hash, expected):
    document, digest = _read_json(path)
    if document.get("packet_sha256") != packet_hash:
        raise ValueError(f"{path}: packet_sha256 differs from the packet bytes")
    annotator_id = _text(document.get("annotator_id"), "annotator_id").strip()
    ratings = {}
    for value in _array(document.get("ratings"), "ratings"):
        row = _object(value, "rating")
        key = (_text(row.get("unit_id"), "unit_id"), _text(row.get("block"), "block"))
        if key not in expected:
            raise ValueError(f"{path}: rating outside the packet {key!r}")
        if key in ratings:
            raise ValueError(f"{path}: duplicate rating {key!r}")
        status = row.get("status")
        if status not in STATUSES:
            raise ValueError(f"{path}: invalid status for {key!r}")
        label = f"{path}: rating {key!r}"
        _text(row.get("basis"), f"{label} basis")
        if status in ("present", "ambiguous"):
            _text(row.get("locator"), f"{label} locator")
        if status == "absent_in_explicit_scope":
            _text(row.get("explicit_scope"), f"{label} explicit_scope")
        if "alternatives" in row or status == "ambiguous":
            alternatives = _array(row.get("alternatives"), f"{label} alternatives")
            readings = {_text(item, f"{label} alternative").strip() for item in alternatives}
            if status == "ambiguous" and len(readings) < 2:
                raise ValueError(f"{label} requires at least two distinct alternatives")
        ratings[key] = status

    missing = expected - ratings.keys()
    if missing:
        raise ValueError(f"{path}: missing ratings {sorted(missing)!r}")
    return {"annotator_id": annotator_id, "sha256": digest}, ratings


def _block_agreement(pairs):
    matrix = {first: dict.fromkeys(STATUSES, 0) for first in STATUSES}
    comparable_counts = Counter()
    comparable_pairs = disagreements = 0
    for first, second in pairs:
        matrix[first][second] += 1
        if first not in EXCLUDED and second not in EXCLUDED:
            comparable_pairs += 1
            disagreements += first != second
            comparable_counts.update((first, second))

    observed = expected = alpha = None
    if comparable_pairs:
        observed = disagreements / comparable_pairs
        n = 2 * comparable_pairs
        expected = 1 - sum(count * (count - 1) for count in comparable_counts.values()) / (n * (n - 1))
        if expected > 0:
            alpha = 1 - observed / expected

    return {
        "pairs": len(pairs),
        "comparable_pairs": comparable_pairs,
        "excluded_pairs": len(pairs) - comparable_pairs,
        "comparable_fraction": comparable_pairs / len(pairs) if pairs else None,
        "observed_disagreement": observed,
        "expected_disagreement": expected,
        "alpha": alpha,
        "matrix": matrix,
        "status_distributions": {
            "first": {status: sum(matrix[status].values()) for status in STATUSES},
            "second": {status: sum(row[status] for row in matrix.values()) for status in STATUSES},
        },
    }


def create_agreement(packet_path: Path, first_path: Path, second_path: Path, output: Path) -> None:
    packet, packet_hash = _read_json(packet_path)
    pairs = _packet_pairs(packet)
    first, first_ratings = _read_ratings(first_path, packet_hash, pairs)
    second, second_ratings = _read_ratings(second_path, packet_hash, pairs)
    if first["annotator_id"].casefold() == second["annotator_id"].casefold():
        raise ValueError("annotator_id values must identify different annotators")

    report = {
        "codebook_id": CODEBOOK_ID,
        "split": packet["split"],
        "packet_sha256": packet_hash,
        "first": first,
        "second": second,
        "blocks": {
            block: _block_agreement(
                [(first_ratings[key], second_ratings[key]) for key in pairs if key[1] == block]
            )
            for block in BLOCKS
        },
    }
    _write_new(output, _json_text(report))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    packet = commands.add_parser("packet", help="create a blind packet and blank template")
    packet.add_argument("--frame", required=True, type=Path)
    packet.add_argument("--split", required=True, choices=SPLITS)
    packet.add_argument("--out", required=True, type=Path)
    agreement = commands.add_parser("agreement", help="compare two completed rating files")
    agreement.add_argument("--packet", required=True, type=Path)
    agreement.add_argument("--first", required=True, type=Path)
    agreement.add_argument("--second", required=True, type=Path)
    agreement.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "packet":
            create_packet(args.frame, args.split, args.out)
        else:
            create_agreement(args.packet, args.first, args.second, args.out)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
