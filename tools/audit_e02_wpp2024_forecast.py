"""Сравнить опубликованные кривые Капицы с оценками WPP 2024."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from decimal import Decimal
from math import atan2, sqrt
from pathlib import Path
from statistics import mean

# UN DESA Population Division (2024), World Population Prospects 2024, Online Edition.
# CC BY 3.0 IGO. Точный адрес и правила отбора — в TASK-E02-WPP2024-FORECAST.md.
SOURCE_SHA256 = "66b84489fd7875b62de9b40d960b803b8c8439367c98deab89c2f770970925b9"
EDITIONS = {
    1992: (190, 2010, 40),
    1996: (186, 2007, 42),
    2009: (163, 1995, 45),
}
LAST_YEAR = 2023
COMMON_START = 2011


def world_estimates(raw):
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"SHA-256 WPP 2024: получен {digest}, ожидался {SOURCE_SHA256}")

    estimates = {}
    with io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(raw)), encoding="utf-8-sig",
                          newline="") as stream:
        rows = csv.DictReader(stream)
        required = {"LocID", "Location", "VarID", "Variant", "Time", "MidPeriod", "PopTotal"}
        if not required.issubset(rows.fieldnames or ()):
            raise ValueError("Отсутствуют обязательные поля WPP 2024")
        for row in rows:
            if row["LocID"] != "900" or row["VarID"] != "2" or row["Variant"] != "Medium":
                continue
            year = int(row["Time"])
            if not 1950 <= year <= LAST_YEAR:
                continue
            count_thousands = Decimal(row["PopTotal"])
            if (row["Location"] != "World" or Decimal(row["MidPeriod"]) != year + Decimal("0.5")
                    or year in estimates or not count_thousands.is_finite() or count_thousands <= 0):
                raise ValueError(f"Некорректная или повторная строка World за {year} год")
            estimates[year] = count_thousands

    if set(estimates) != set(range(1950, LAST_YEAR + 1)):
        raise ValueError("Требуется по одной оценке World на каждый 1950–2023 год")
    if abs(estimates[LAST_YEAR] / 1000 - Decimal("8091.7")) > Decimal("0.05"):
        raise ValueError("Значение World за 2023 год расходится с бюллетенем ООН")
    return estimates


def score(predictions, estimates, start):
    errors = [1000 * (predictions[year] - estimates[year])
              for year in range(start, LAST_YEAR + 1)]
    increment_errors = [right - left for left, right in zip(errors, errors[1:])]
    return {
        "start_year": start,
        "years": len(errors),
        "bias_million": mean(errors),
        "mae_million": mean(map(abs, errors)),
        "rmse_million": sqrt(mean(value ** 2 for value in errors)),
        "max_absolute_million": max(map(abs, errors)),
        "2023_error_million": errors[-1],
        "positive_errors": sum(value > 0 for value in errors),
        "negative_errors": sum(value < 0 for value in errors),
        "increment_bias_million_per_year": mean(increment_errors),
        "increment_mae_million_per_year": mean(map(abs, increment_errors)),
    }


def audit(raw):
    estimates = {year: float(count / 1_000_000) for year, count in world_estimates(raw).items()}
    output = {"source_sha256": SOURCE_SHA256, "source_size": len(raw), "estimates_2023_billion":
              estimates[LAST_YEAR], "unit_predictions_and_estimates": "billion persons",
              "editions": {}}
    for release, (c, t1, tau) in EDITIONS.items():
        anchor = release - 1
        slope = (estimates[anchor] - estimates[anchor - 10]) / 10
        years = range(release + 1, LAST_YEAR + 1)
        predictions = {
            "formula_year_label": {year: c / tau * atan2(tau, t1 - year) for year in years},
            "formula_midyear": {year: c / tau * atan2(tau, t1 - (year + 0.5)) for year in years},
            "linear_extrapolation": {year: estimates[anchor] + slope * (year - anchor)
                                     for year in years},
        }
        output["editions"][release] = {
            "parameters": {"C_billion_person_years": c, "T1": t1, "tau": tau},
            "linear_anchor_year": anchor,
            "linear_slope_billion_per_year": slope,
            "scores": {name: {"own": score(values, estimates, release + 1),
                              "common": score(values, estimates, COMMON_START)}
                       for name, values in predictions.items()},
            "values": {year: {"estimate": estimates[year],
                              **{name: values[year] for name, values in predictions.items()}}
                       for year in years},
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Официальный CSV.gz")
    parser.add_argument("--out", type=Path, required=True, help="Файл результата JSON")
    args = parser.parse_args()
    report = audit(args.source.read_bytes())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
                          + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
