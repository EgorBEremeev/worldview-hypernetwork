"""Синтетический контроль границ по W и одинаковых интервалов Δt и ΔΘ."""

import argparse
import hashlib
import json
import platform
import subprocess
from math import floor, log
from pathlib import Path
from random import Random
from statistics import median, variance

PROTOCOL = Path("hypotheses/protocols/E08-B-change-points-v0.1.0.md")
TRAIN = range(821000, 821030)
HOLDOUT = range(822000, 822030)
STEP = 0.25
STEPS = 480
GAPS = ((97, 105), (229, 237), (321, 332))


def panel(seed, truth):
    rates = Random(seed)
    theta = [0.0]
    for index in range(STEPS):
        if index % 16 == 0:
            rate = rates.uniform(0.4, 1.6)
        theta.append(theta[-1] + STEP * rate)
    if truth == "calendar":
        levels = [index // 16 for index in range(STEPS + 1)]
    elif truth == "clock":
        levels = [floor(value / 4) for value in theta]
    else:
        levels = [0] * (STEPS + 1)
    noise = Random(seed * 3 + {"calendar": 0, "clock": 1, "null": 2}[truth])
    observations = [level + noise.gauss(0, 0.05) for level in levels]
    return theta, observations


def calibrate():
    no_change, change = [], []
    for seed in TRAIN:
        _, null = panel(seed, "null")
        _, step = panel(seed, "calendar")
        no_change.extend(abs(right - left) for left, right in zip(null, null[1:]))
        change.extend(abs(step[index] - step[index - 1]) for index in range(16, STEPS + 1, 16))
    highest_null, lowest_change = max(no_change), min(change)
    return {
        "maximum_null_increment": highest_null,
        "minimum_known_change": lowest_change,
        "threshold": (highest_null + lowest_change) / 2 if highest_null < lowest_change else None,
    }


def boundaries(observations, threshold):
    return [
        index for index, (left, right) in enumerate(zip(observations, observations[1:]), 1)
        if left is not None and right is not None and abs(right - left) >= threshold
    ]


def compare(seed, truth, threshold, *, missing=False):
    theta, observations = panel(seed, truth)
    if missing:
        for first, last in GAPS:
            observations[first:last + 1] = [None] * (last - first + 1)
    detected = boundaries(observations, threshold)
    accepted, rejected = [], []
    for start, stop in zip(detected, detected[1:]):
        if any(value is None for value in observations[start:stop + 1]):
            rejected.append([start, stop])
        else:
            accepted.append([start, stop])

    calendar_variance = clock_variance = difference = None
    if len(accepted) >= 3:
        calendar_variance = variance(log(STEP * (stop - start)) for start, stop in accepted)
        clock_variance = variance(log(theta[stop] - theta[start]) for start, stop in accepted)
        difference = calendar_variance - clock_variance
    return {
        "seed": seed,
        "boundaries": detected,
        "accepted": accepted,
        "rejected_missing_W": rejected,
        "variance_log_calendar": calendar_variance,
        "variance_log_clock": clock_variance,
        "variance_difference": difference,
    }


def run():
    calibration = calibrate()
    results = {"calibration": calibration, "scenarios": {}, "checks": {}}
    threshold = calibration["threshold"]
    if threshold is None:
        return {**results, "passed": False}
    scenarios = {
        "calendar": [compare(seed, "calendar", threshold) for seed in HOLDOUT],
        "clock": [compare(seed, "clock", threshold) for seed in HOLDOUT],
        "null": [compare(seed, "null", threshold) for seed in HOLDOUT],
        "gaps": [compare(seed, "clock", threshold, missing=True) for seed in HOLDOUT],
    }
    calendar_correct = sum(
        row["variance_difference"] is not None and row["variance_difference"] < -0.01
        for row in scenarios["calendar"]
    )
    clock_correct = sum(
        row["variance_difference"] is not None and row["variance_difference"] > 0.01
        for row in scenarios["clock"]
    )
    checks = {
        "calendar": calendar_correct >= 27,
        "clock": clock_correct >= 27,
        "null": not any(row["boundaries"] for row in scenarios["null"]),
        "gaps": all(
            row["rejected_missing_W"]
            and all(stop < left or start > right for start, stop in row["accepted"] for left, right in GAPS)
            for row in scenarios["gaps"]
        ),
    }
    medians = {}
    for name, rows in scenarios.items():
        differences = [
            row["variance_difference"] for row in rows if row["variance_difference"] is not None
        ]
        medians[name] = median(differences) if differences else None
    return {
        **results,
        "scenarios": scenarios,
        "checks": checks,
        "correct_panels": {"calendar": calendar_correct, "clock": clock_correct},
        "median_variance_difference": medians,
        "passed": all(checks.values()),
    }


def _encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = run()
    encoded = _encoded(result)
    manifest = {
        "experiment_id": "E08",
        "evidence_level": "B",
        "scope": "change_points_v0.1.0",
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], encoding="utf-8").strip(),
        "protocol_sha256": _sha(PROTOCOL.read_bytes()),
        "implementation_sha256": _sha(Path(__file__).read_bytes()),
        "python": platform.python_version(),
        "train_seeds": list(TRAIN),
        "holdout_seeds": list(HOLDOUT),
        "results_sha256": _sha(encoded),
    }
    args.out.mkdir(exist_ok=False)
    (args.out / "results.json").write_bytes(encoded)
    (args.out / "manifest.json").write_bytes(_encoded(manifest))
    print(_encoded({"results_sha256": _sha(encoded), "checks": result["checks"], "passed": result["passed"]}).decode().strip())


if __name__ == "__main__":
    main()
