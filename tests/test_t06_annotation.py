import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


TOOL = Path(__file__).resolve().parents[1] / "tools" / "t06_annotation.py"
PUBLIC_EVIDENCE = {
    "release_id": "release-1",
    "record_id": "record-1",
    "locator": "3–5",
    "edition": "édition 1",
    "language": "lang",
    "genre": "test genre",
    "date_status": "unknown",
    "place_status": "unknown",
    "source_url": "https://example.test/record",
    "context": "Текст",
}


def run_tool(*args):
    return subprocess.run(
        [sys.executable, "-X", "utf8", str(TOOL), *map(str, args)],
        check=False,
        text=True,
        encoding="utf-8",
        capture_output=True,
    )


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frame(units=4):
    return {
        "codebook_id": "T06-W-pilot-v0.1.0",
        "unit_selection_notes": "private",
        "units": [
            {
                "unit_id": f"unit-{index}",
                "family_id": f"family-{index}",
                "split": "calibration" if index < units else "holdout",
                "evidence": {**PUBLIC_EVIDENCE, "predicted_labels": "private"},
                "exposure": "private",
            }
            for index in range(units + 1)
        ],
    }


def make_packet(tmp_path, units=4):
    frame_path = write(tmp_path / "frame.json", frame(units))
    output = tmp_path / "out"
    result = run_tool("packet", "--frame", frame_path, "--split", "calibration", "--out", output)
    assert result.returncode == 0, result.stderr
    return frame_path, output / "packet.json", output / "template.json"


def rating(template, annotator, pol, res=None):
    value = read(template)
    value["annotator_id"] = annotator
    codes = {"W-POL": iter(pol), "W-RES": iter(pol if res is None else res)}
    for row in value["ratings"]:
        row["status"] = next(codes[row["block"]])
        row["basis"] = "basis"
        row["locator"] = "3–5"
        row["explicit_scope"] = "lines 3–5"
        if row["status"] == "ambiguous":
            row["alternatives"] = ["first reading", "second reading"]
    return value


def agreement(tmp_path, packet, first, second):
    output = tmp_path / "report.json"
    result = run_tool(
        "agreement",
        "--packet", packet,
        "--first", first,
        "--second", second,
        "--out", output,
    )
    return result, output


def test_packet_is_blind_and_template_hashes_exact_bytes(tmp_path):
    original, packet_path, template_path = make_packet(tmp_path, units=2)
    packet = read(packet_path)
    assert packet == {
        "codebook_id": "T06-W-pilot-v0.1.0",
        "frame_sha256": digest(original),
        "split": "calibration",
        "blocks": ["W-POL", "W-RES"],
        "units": [{"unit_id": f"unit-{index}", "evidence": PUBLIC_EVIDENCE} for index in range(2)],
    }
    template = read(template_path)
    assert template["packet_sha256"] == digest(packet_path)
    assert template["annotator_id"] == ""
    assert [
        (row["unit_id"], row["block"], row["status"]) for row in template["ratings"]
    ] == [
        ("unit-0", "W-POL", ""),
        ("unit-0", "W-RES", ""),
        ("unit-1", "W-POL", ""),
        ("unit-1", "W-RES", ""),
    ]
    second_dir = tmp_path / "same-packet"
    result = run_tool("packet", "--frame", original, "--split", "calibration", "--out", second_dir)
    assert result.returncode == 0, result.stderr
    assert (second_dir / "template.json").read_bytes() == template_path.read_bytes()
    result = run_tool("packet", "--frame", original, "--split", "holdout", "--out", second_dir)
    assert result.returncode == 2
    assert (second_dir / "packet.json").read_bytes() == packet_path.read_bytes()


def test_agreement_partial_and_perfect_with_excluded_statuses(tmp_path):
    _, packet, template = make_packet(tmp_path)
    first = write(
        tmp_path / "a.json",
        rating(template, "first", ["present", "unknown", "present", "not_sampled"]),
    )
    second = write(
        tmp_path / "b.json",
        rating(
            template,
            "second",
            ["present", "unknown", "unknown", "not_applicable"],
            ["present", "unknown", "present", "not_applicable"],
        ),
    )
    original = [digest(path) for path in (packet, first, second)]
    result, output = agreement(tmp_path, packet, first, second)
    assert result.returncode == 0, result.stderr
    report = read(output)
    assert [report["packet_sha256"], report["first"]["sha256"], report["second"]["sha256"]] == original
    assert [digest(path) for path in (packet, first, second)] == original

    partial = report["blocks"]["W-POL"]
    assert partial["alpha"] == pytest.approx(4 / 9)
    assert partial["observed_disagreement"] == pytest.approx(1 / 3)
    assert partial["expected_disagreement"] == pytest.approx(3 / 5)
    assert partial["comparable_pairs"] == 3
    assert partial["excluded_pairs"] == 1
    assert partial["comparable_fraction"] == 0.75
    assert partial["matrix"]["not_sampled"]["not_applicable"] == 1
    assert partial["matrix"]["present"]["unknown"] == 1
    assert partial["matrix"]["unknown"]["present"] == 0
    assert partial["status_distributions"]["second"]["not_applicable"] == 1
    assert partial["status_distributions"]["first"]["not_sampled"] == 1
    assert len(partial["matrix"]["unknown"]) == len(partial["matrix"]) == 6
    assert report["blocks"]["W-RES"]["alpha"] == 1

    report_bytes = output.read_bytes()
    result, _ = agreement(tmp_path, packet, first, second)
    assert result.returncode == 2
    assert output.read_bytes() == report_bytes


def test_agreement_null_for_constant_or_no_comparable_pairs(tmp_path):
    _, packet, template = make_packet(tmp_path, units=2)
    first = write(
        tmp_path / "a.json", rating(template, "a", ["unknown"] * 2, ["not_sampled"] * 2)
    )
    second = write(
        tmp_path / "b.json", rating(template, "b", ["unknown"] * 2, ["present"] * 2)
    )
    result, output = agreement(tmp_path, packet, first, second)
    assert result.returncode == 0, result.stderr
    blocks = read(output)["blocks"]
    assert blocks["W-POL"]["alpha"] is None
    assert blocks["W-POL"]["expected_disagreement"] == 0
    assert blocks["W-RES"]["alpha"] is None
    assert blocks["W-RES"]["comparable_pairs"] == 0
    assert blocks["W-RES"]["comparable_fraction"] == 0


def test_packet_rejects_family_leak_and_unstructured_context(tmp_path):
    content = frame(units=1)
    content["units"][1]["family_id"] = content["units"][0]["family_id"]
    path = write(tmp_path / "frame.json", content)
    output = tmp_path / "out"
    result = run_tool("packet", "--frame", path, "--split", "calibration", "--out", output)
    assert result.returncode == 2
    assert "occurs in both splits" in result.stderr
    assert not output.exists()

    content = frame(units=1)
    content["units"][0]["evidence"]["context"] = {"private": "side channel"}
    write(path, content)
    result = run_tool("packet", "--frame", path, "--split", "calibration", "--out", output)
    assert result.returncode == 2
    assert "evidence.context" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("hash", "packet_sha256"),
        ("version", "codebook_id"),
        ("same", "different annotators"),
        ("missing", "missing ratings"),
        ("repeated", "duplicate rating"),
        ("outside", "outside the packet"),
        ("locator", "locator"),
        ("basis", "basis"),
        ("scope", "explicit_scope"),
        ("alternatives", "distinct alternatives"),
    ],
)
def test_agreement_rejects_invalid_ratings(tmp_path, case, error):
    _, packet, template = make_packet(tmp_path, units=1)
    first = write(tmp_path / "a.json", rating(template, "a", ["present"], ["unknown"]))
    value = rating(template, "b", ["ambiguous"], ["absent_in_explicit_scope"])
    if case == "hash":
        value["packet_sha256"] = "0" * 64
    elif case == "version":
        original = read(packet)
        original["codebook_id"] = "other"
        write(packet, original)
    elif case == "same":
        value["annotator_id"] = " a "
    elif case == "missing":
        value["ratings"].pop()
    elif case == "repeated":
        value["ratings"].append(value["ratings"][0])
    elif case == "outside":
        value["ratings"][0]["unit_id"] = "omitted-unit"
    elif case == "locator":
        value["ratings"][0]["locator"] = " "
    elif case == "basis":
        value["ratings"][0]["basis"] = ""
    elif case == "scope":
        value["ratings"][1]["explicit_scope"] = " "
    elif case == "alternatives":
        value["ratings"][0]["alternatives"] = ["same", " same "]
    second = write(tmp_path / "b.json", value)
    result, output = agreement(tmp_path, packet, first, second)
    assert result.returncode == 2
    assert error in result.stderr
    assert not output.exists()


def test_packet_rejects_empty_split(tmp_path):
    path = write(tmp_path / "frame.json", frame(units=0))
    output = tmp_path / "out"
    result = run_tool("packet", "--frame", path, "--split", "calibration", "--out", output)
    assert result.returncode == 2
    assert "no units in split" in result.stderr
    assert not output.exists()
