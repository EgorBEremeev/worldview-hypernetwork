"""Проверить и извлечь мировой ряд из выпуска HYDE 3.3."""

import argparse
import csv
import hashlib
import io
import json
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile


def world_series(raw):
    rows = [line.split() for line in raw.decode("utf-8").splitlines() if line.strip()]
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

    return years, totals, max_difference


def read_utrecht_archive(path):
    with ZipFile(path) as archive:
        if archive.namelist().count("popc_r.txt") != 1:
            raise ValueError("в первичном архиве должен быть единственный popc_r.txt")
        member_with_crc_error = archive.testzip()
        if member_with_crc_error is not None:
            raise ValueError(f"не совпадает CRC члена ZIP: {member_with_crc_error}")
        return world_series(archive.read("popc_r.txt"))


def read_datahub_directory(directory):
    years, totals, max_difference = world_series((directory / "popc_r.txt").read_bytes())
    with (directory / "data/population.csv").open(encoding="utf-8", newline="") as stream:
        provided = [(int(row["year"]), int(row["population"])) for row in csv.DictReader(stream)]
    if provided != [(year, round(total)) for year, total in zip(years, totals)]:
        raise ValueError("data/population.csv: опубликованный CSV не совпадает с округлением Total")
    return years, totals, max_difference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--input", type=Path, help="каталог пакета DataHub")
    sources.add_argument("--archive", type=Path, help="первичный архив Utrecht University")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.archive is not None:
        years, totals, max_difference = read_utrecht_archive(args.archive)
    else:
        years, totals, max_difference = read_datahub_directory(args.input)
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
