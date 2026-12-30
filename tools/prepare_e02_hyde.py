"""Проверить и извлечь мировой ряд из пакета DataHub HYDE 3.3.0."""

import argparse
import csv
import hashlib
import io
import json
from decimal import Decimal
from pathlib import Path


def world_series(directory):
    regions_file = directory / "popc_r.txt"
    rows = [line.split() for line in regions_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or rows[0][0] != "region":
        raise ValueError("popc_r.txt: заголовок региона отсутствует")
    years = [int(value) for value in rows[0][1:]]
    if not years or years != sorted(set(years)):
        raise ValueError("popc_r.txt: годы должны возрастать и быть уникальными")
    regions = {}
    for region, *values in rows[1:]:
        if region in regions or len(values) != len(years):
            raise ValueError(f"popc_r.txt: повтор или неполный регион {region}")
        estimates = [Decimal(value) for value in values]
        if any(not value.is_finite() or value < 0 for value in estimates):
            raise ValueError(f"popc_r.txt: недопустимое значение в регионе {region}")
        regions[region] = estimates

    totals = regions.pop("Total", None)
    if totals is None or set(regions) != {str(index) for index in range(1, 28)}:
        raise ValueError("popc_r.txt: ожидались Total и все 27 регионов")
    max_difference = Decimal(0)
    for year, total, *regional in zip(years, totals, *regions.values()):
        difference = abs(sum(regional) - total)
        max_difference = max(max_difference, difference)
        if total <= 0 or difference > Decimal("0.001"):
            raise ValueError(f"popc_r.txt: сумма регионов и Total расходятся в {year} году")

    with (directory / "data/population.csv").open(encoding="utf-8", newline="") as stream:
        provided = [(int(row["year"]), int(row["population"])) for row in csv.DictReader(stream)]
    if provided != [(year, round(total)) for year, total in zip(years, totals)]:
        raise ValueError("data/population.csv: опубликованный CSV не совпадает с округлением Total")
    return years, totals, max_difference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    years, totals, max_difference = world_series(args.input)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("year", "population_people"))
    writer.writerows((year, format(total, "f")) for year, total in zip(years, totals))
    encoded = stream.getvalue().encode("utf-8")
    with args.out.open("xb") as target:
        target.write(encoded)
    print(json.dumps({
        "rows": len(years),
        "max_region_sum_difference_people": str(max_difference),
        "series_sha256": hashlib.sha256(encoded).hexdigest(),
    }))


if __name__ == "__main__":
    main()
