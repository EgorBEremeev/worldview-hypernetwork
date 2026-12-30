"""Воспроизводимое сравнение моделей на версионированном мировом ряде."""

import csv
import hashlib
import io
import json
import platform
import subprocess
from collections import Counter
from math import e, exp, expm1, fsum, isfinite, log, sqrt
from pathlib import Path
from statistics import median

from .fitting import fit_models
from .published import C, T1, population, published_result

PROTOCOL = Path("hypotheses/protocols/E02-v1.0.0.md")
SCENARIOS = {
    "primary": (1, 1850, "rows"),
    "earlier_end": (1, 1800, "rows"),
    "later_start": (1000, 1850, "rows"),
    "calendar_weights": (1, 1850, "calendar"),
}
HOLDOUT = (1851, 1900)
LEVELS = ((300e6, 300e6 * e), (500e6, 1e9))
LIFESPANS = (20, 21, 30)
REQUIRED_COLUMNS = {"year", "population_people"}
INTERVAL_COLUMNS = {"population_lower_people", "population_upper_people"}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _within(path, parent, label):
    path = path.resolve()
    if path == parent or not path.is_relative_to(parent):
        raise ValueError(f"{label}: требуется путь внутри {parent}")
    return path


def _positive_number(value):
    result = float(value)
    if not isfinite(result) or result <= 0:
        raise ValueError("ожидается конечное положительное число")
    return result


def _read_csv(raw):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    fields = reader.fieldnames or []
    if len(set(fields)) != len(fields) or set(fields) not in (
        REQUIRED_COLUMNS, REQUIRED_COLUMNS | INTERVAL_COLUMNS
    ):
        raise ValueError("CSV должен содержать year, population_people и, при наличии, обе границы")

    observations, exclusions, counts = [], [], Counter()
    for row in reader:
        line = reader.line_num
        try:
            if None in row or None in row.values():
                raise ValueError("неверное число полей")
            year = int(row["year"])
            counts[year] += 1
            if not 1 <= year <= HOLDOUT[1]:
                exclusions.append({"line": line, "year": year, "reason": "outside_protocol_years"})
                continue

            estimate = _positive_number(row["population_people"])
            observation = {"year": year, "population_people": estimate, "line": line}
            if INTERVAL_COLUMNS <= row.keys():
                lower = row["population_lower_people"].strip()
                upper = row["population_upper_people"].strip()
                if lower or upper:
                    limits = [_positive_number(value) for value in (lower, upper)]
                    if not limits[0] <= estimate <= limits[1]:
                        raise ValueError("оценка вне допустимого интервала")
                    observation["population_interval_people"] = limits
            observations.append(observation)
        except (TypeError, ValueError) as error:
            exclusions.append({"line": line, "reason": "invalid_row", "detail": str(error)})

    unique = []
    for observation in observations:
        year = observation["year"]
        if counts[year] > 1:
            exclusions.append({"line": observation["line"], "year": year, "reason": "duplicate_year"})
        else:
            unique.append(observation)
    return sorted(unique, key=lambda row: row["year"]), sorted(exclusions, key=lambda row: row["line"])


def _source_manifest(raw, series, root):
    source = json.loads(raw.decode("utf-8"))
    if not isinstance(source, dict):
        raise ValueError("манифест источника должен быть объектом JSON")
    for field in ("release_id", "release_url", "retrieved_at_utc", "coverage", "license", "method"):
        if not isinstance(source.get(field), str) or not source[field].strip():
            raise ValueError(f"манифест источника: требуется {field}")
    if source.get("population_unit") != "persons" or source.get("series_sha256") != _sha(series):
        raise ValueError("единица или SHA-256 ряда не совпадает с манифестом")
    if source.get("analysis_use") not in ("protocol", "exploratory"):
        raise ValueError("манифест источника: укажите область применения protocol или exploratory")
    files = source.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("манифест источника: требуется список исходных файлов")
    raw_dir = (root / "data/raw").resolve()
    for entry in files:
        if not isinstance(entry, dict) or not all(
            isinstance(entry.get(field), str) and entry[field] for field in ("path", "url", "sha256")
        ):
            raise ValueError("манифест источника: требуется путь, URI и SHA-256 каждого входа")
        relative = Path(entry["path"])
        if relative.is_absolute():
            raise ValueError("манифест источника: требуется относительный путь к оригиналу")
        path = _within(root / relative, raw_dir, "оригинал")
        if _file_sha(path) != entry["sha256"]:
            raise ValueError(f"SHA-256 оригинала не совпадает с манифестом: {relative}")
    return source


def _calendar_weights(years):
    edges = [years[0], *((a + b) / 2 for a, b in zip(years, years[1:])), years[-1]]
    return [right - left for left, right in zip(edges, edges[1:])]


def _rmse(residuals):
    return sqrt(fsum(value ** 2 for value in residuals) / len(residuals))


def _evaluate(holdout, predict_log):
    forecasts = []
    for obs in holdout:
        predicted_log = predict_log(obs["year"])
        residual = None if predicted_log is None else predicted_log - log(obs["population_people"])
        forecasts.append({
            **obs,
            "prediction_people": None if predicted_log is None else exp(predicted_log),
            "log_residual": residual,
        })
    residuals = [row["log_residual"] for row in forecasts if row["log_residual"] is not None]
    complete = len(residuals) == len(holdout) and len(holdout) >= 3
    return {
        "status": "complete" if complete else "incomplete",
        "log_rmse": _rmse(residuals) if complete else None,
        "median_absolute_relative_error": median(abs(expm1(value)) for value in residuals) if complete else None,
        "predictions": forecasts,
    }


def _exposure(a, tc, first_train_year):
    exposure = []
    for n1, n2 in LEVELS:
        start, stop = tc - a / n1, tc - a / n2
        y = a * log(n2 / n1)
        exposure.append({
            "population_people": [n1, n2],
            "crossing_years": [start, stop],
            "within_protocol_years": first_train_year <= start < stop <= HOLDOUT[1],
            "person_years": y,
            "equivalent_lives": {str(lifespan): y / lifespan for lifespan in LIFESPANS},
        })
    return exposure


def _scenario(observations, holdout, window):
    start, stop, weighting = window
    train = [row for row in observations if start <= row["year"] <= stop]
    years = [row["year"] for row in train]
    result = {"training_window": [start, stop], "training_years": years, "weighting": weighting}
    if len(years) < 8 or len(holdout) < 3:
        return {**result, "status": "insufficient_coverage"}

    weights = _calendar_weights(years) if weighting == "calendar" else [1.0] * len(years)
    result["training_weights"] = weights
    models = fit_models(years, [obs["population_people"] for obs in train], weights)
    fits = {}
    for name, fit in models.items():
        score = _evaluate(holdout, fit.log_population)
        row = {
            "parameters": fit.parameters,
            "train_log_rmse": fit.train_log_rmse,
            "boundary": fit.boundary,
            "pole_profile": fit.profile,
            "holdout": score,
        }
        if name == "hyperbolic":
            row["exposure"] = _exposure(fit.parameters["a"], fit.parameters["tc"], years[0])
        fits[name] = row
    ranking = [name for name in fits if fits[name]["holdout"]["log_rmse"] is not None]
    ranking.sort(key=lambda name: (fits[name]["holdout"]["log_rmse"], name))
    return {**result, "status": "calculated", "fits": fits, "ranking_by_holdout_log_rmse": ranking}


def run(series_path, manifest_path, out, *, root=None):
    """Записать результаты и манифест последним в новом каталоге прогона."""
    root = Path.cwd().resolve() if root is None else Path(root).resolve()
    series_path, manifest_path = (root / series_path).resolve(), (root / manifest_path).resolve()
    output_dir = _within(root / out, (root / "experiments/runs").resolve(), "выход")
    series, manifest = series_path.read_bytes(), manifest_path.read_bytes()
    source = _source_manifest(manifest, series, root)
    try:
        observations, exclusions = _read_csv(series)
    except csv.Error as error:
        raise ValueError(f"не удалось разобрать CSV: {error}") from error
    holdout = [row for row in observations if HOLDOUT[0] <= row["year"] <= HOLDOUT[1]]

    scenarios = {name: _scenario(observations, holdout, window) for name, window in SCENARIOS.items()}
    first_primary = next(iter(scenarios["primary"]["training_years"]), None)
    comparison = {
        "published_hyperbolic": _evaluate(holdout, lambda year: log(C / (T1 - year))),
        "published_model_III": _evaluate(holdout, lambda year: log(population(year))),
    }
    if first_primary is not None:
        comparison["published_hyperbolic"]["exposure"] = _exposure(C, T1, first_primary)

    results = {
        "published": published_result(),
        "source_use": source["analysis_use"],
        "holdout_window": HOLDOUT,
        "holdout_years": [row["year"] for row in holdout],
        "observations": observations,
        "exclusions": exclusions,
        "scenarios": scenarios,
        "published_controls_on_holdout": comparison,
    }
    encoded = _json(results).encode("utf-8")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True, encoding="utf-8"
    ).strip()
    log_lines = [f"{name}: {value['status']}" for name, value in scenarios.items()]
    run_log = ("\n".join(log_lines) + "\n").encode("utf-8")
    run_manifest = {
        "experiment_id": "E02",
        "protocol_version": "1.0.0",
        "protocol_sha256": _file_sha(root / PROTOCOL),
        "run_id": output_dir.name,
        "git_commit": revision,
        "implementation_sha256": {
            path.name: _file_sha(path)
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "source": source,
        "series_sha256": _sha(series),
        "source_manifest_sha256": _sha(manifest),
        "series_path": series_path.as_posix(),
        "source_manifest_path": manifest_path.as_posix(),
        "results_sha256": _sha(encoded),
        "run_log_sha256": _sha(run_log),
        "scenarios": {name: value["status"] for name, value in scenarios.items()},
    }

    output_dir.mkdir(parents=False)
    (output_dir / "results.json").write_bytes(encoded)
    (output_dir / "run.log").write_bytes(run_log)
    (output_dir / "manifest.json").write_bytes(_json(run_manifest).encode("utf-8"))
    return output_dir
