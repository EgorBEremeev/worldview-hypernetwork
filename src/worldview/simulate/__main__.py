"""Запуск одного эксперимента из корня репозитория."""

import argparse
import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import yaml

from worldview.schemas import load_document, validate_manifest, validate_protocol

from . import e03, e04, e05, e06, e07, e08, e10, e11, e12
from .common import fold_seeds


REGISTRY = Path("docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml")
RUNNERS = {"E03": e03.run, "E04": e04.run, "E05": e05.run, "E06": e06.run, "E07": e07.run, "E08": e08.run, "E10": e10.run, "E11": e11.run, "E12": e12.run}


def _within(path, parent, label):
    path = path.resolve()
    if not path.is_relative_to(parent.resolve()) or path == parent.resolve():
        raise ValueError(f"{label}: требуется путь внутри {parent}")
    return path


def _integer(value, label, *, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label}: ожидается целое число не меньше {minimum}")


def _settings(config):
    if config["schema_version"] != "1.0":
        raise ValueError("config.schema_version: ожидается строка 1.0")
    experiment = config["experiment_id"]
    mode = config["mode"]
    if experiment not in RUNNERS or mode not in {"full", "smoke"}:
        allowed = ", ".join(RUNNERS)
        raise ValueError(f"Конфигурация должна выбрать один из экспериментов {allowed} и режим full либо smoke")
    parameters = config["parameters"]
    uncertainty = config["uncertainty"]
    split = config["split"]
    _integer(uncertainty["bootstrap_seed"], "bootstrap_seed", minimum=0)
    _integer(uncertainty["replicates"], "replicates", minimum=2)
    for name in ("train", "holdout"):
        _integer(split[name]["first_seed"], f"split.{name}.first_seed", minimum=0)
        _integer(split[name]["count"], f"split.{name}.count", minimum=2)
    train = set(fold_seeds(split, "train"))
    holdout = set(fold_seeds(split, "holdout"))
    bootstrap = uncertainty["bootstrap_seed"]
    if train & holdout or bootstrap in train | holdout:
        raise ValueError("Обучающие, удержанные и бутстрэп-семена должны быть различны")
    if experiment == "E03":
        sizes = parameters["population_sizes"]
        train_sizes = split["train"]["model_sizes"]
        held_sizes = split["holdout"]["model_sizes"]
        if (
            len(set(train_sizes)) < 2 or not held_sizes or set(train_sizes) & set(held_sizes)
            or not set(train_sizes + held_sizes) <= set(sizes)
        ):
            raise ValueError("E03: требуются разные размеры для обучения и проверки моделей")
        if min(parameters["eta"]) != 0 or max(parameters["eta"]) != 1:
            raise ValueError("E03: для контраста интеграции требуются η=0 и η=1")
    if experiment == "E05":
        count = parameters["pairs_per_world"]
        _integer(count, "pairs_per_world", minimum=1)
        if count > 100:
            raise ValueError("E05: больше 100 пар приводит к пересечению случайных потоков")
        _integer(parameters["smoothing_pseudocount_per_class"], "smoothing_pseudocount_per_class", minimum=1)
    return experiment, sorted(train | holdout | {bootstrap})


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_blob(repo, commit, path):
    result = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "blob", f"{commit}:{path}"], capture_output=True,
    )
    if result.returncode:
        raise ValueError(f"Файл отсутствует в Git HEAD {commit}: {path}")
    return result.stdout


def _code_provenance(root, *, committed_inputs=None):
    package = Path(__file__).resolve().parents[1]
    repo = next((p for p in (root, *package.parents) if (p / ".git").exists()), root)
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, check=True, text=True,
    ).stdout.strip()

    if committed_inputs is not None:
        for path, digest in committed_inputs.items():
            if hashlib.sha256(_git_blob(repo, commit, path)).hexdigest() != digest:
                raise ValueError(f"Вход отличается от Git HEAD {commit}: {path}")

    digest = hashlib.sha256()
    source_paths = set()
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(package).as_posix()
        name = relative.encode("utf-8")
        content = path.read_bytes()
        if committed_inputs is not None:
            source = f"src/worldview/{relative}"
            source_paths.add(source)
            if content != _git_blob(repo, commit, source):
                raise ValueError(f"Исходник отличается от Git HEAD {commit}: {source}")
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)

    if committed_inputs is not None:
        committed_names = subprocess.run(
            ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", "-z", commit, "--", "src/worldview/"],
            capture_output=True, check=True,
        ).stdout.decode("utf-8").split("\0")
        missing = sorted(name for name in committed_names if name.endswith(".py") and name not in source_paths)
        if missing:
            raise ValueError(f"Исходники из Git HEAD {commit} отсутствуют: {', '.join(missing)}")

    return {"commit": commit, "version": version("worldview-hypernetwork"), "sha256": digest.hexdigest()}


def _available_inputs(paths, root):
    return {path.relative_to(root).as_posix(): _sha256(path) for path in paths}


def _json_text(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"


def _write_new(path, text):
    with path.open("x", encoding="utf-8", newline="\n") as destination:
        destination.write(text)


def run_experiment(config_path, output_path, *, root):
    root = root.resolve()
    config_path = _within(root / config_path, root / "configs/experiments", "config")
    output_path = _within(root / output_path, root / "experiments/runs", "out")
    if output_path.exists():
        raise ValueError(f"out: каталог уже существует: {output_path}")

    initial_config_hash = _sha256(config_path)
    config = load_document(config_path)
    experiment, seeds = _settings(config)
    registry_path = root / REGISTRY
    protocol_path = _within(root / config["protocol"], root / "hypotheses/protocols", "protocol")
    paths = (config_path, protocol_path, registry_path, root / "uv.lock")
    inputs = _available_inputs(paths, root)
    if inputs[config_path.relative_to(root).as_posix()] != initial_config_hash:
        raise ValueError("Конфигурация изменилась во время чтения")
    registry = load_document(registry_path)
    protocol = load_document(protocol_path)
    validate_protocol(protocol, registry)
    if protocol["experiment_id"] != experiment:
        raise ValueError("Номер эксперимента конфигурации не совпадает с протоколом")
    if config["mode"] == "full":
        config_key = config_path.relative_to(root).as_posix()
        if protocol["configuration"] != config_key or protocol["configuration_sha256"] != inputs[config_key]:
            raise ValueError("Основной запуск требует зафиксированные путь и SHA-256 конфигурации")

    if inputs != _available_inputs(paths, root):
        raise ValueError("Входные файлы изменились во время чтения")
    code = _code_provenance(root, committed_inputs=inputs if config["mode"] == "full" else None)
    results = RUNNERS[experiment](config, registry)
    if inputs != _available_inputs(paths, root):
        raise ValueError("Входные файлы изменились во время прогона")
    if code != _code_provenance(root):
        raise ValueError("Рабочий исходный код или HEAD изменился во время прогона")

    results.update(
        schema_version="1.0", experiment_id=experiment, protocol_version=protocol["protocol_version"],
        evidence_level="B", data_kind="synthetic", mode=config["mode"],
    )
    deviations = ["Малый технический прогон, параметры отличаются от полной матрицы."] if config["mode"] == "smoke" else []
    output = {
        "results.json": _json_text(results),
        "run.log": (
            f"Эксперимент {experiment}, версия протокола {protocol['protocol_version']}\n"
            f"Уровень B, синтетические данные, режим {config['mode']}\n"
            f"Обучающих единиц: {config['split']['train']['count']}\n"
            f"Удержанных единиц: {config['split']['holdout']['count']}\n"
            f"Фиксированных повторов бутстрэпа: {config['uncertainty']['replicates']}\n"
            "Вычисления завершены. Неопределённость и отрицательные исходы записаны в results.json.\n"
        ),
    }
    manifest = {
        "schema_version": "1.0",
        "run_id": output_path.name,
        "experiment_id": experiment,
        "protocol_version": protocol["protocol_version"],
        "evidence_level": "B",
        "data_kind": "synthetic",
        "code": code,
        "inputs": inputs,
        "environment": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "pyyaml": yaml.__version__,
        },
        "parameters": {
            key: config[key] for key in ("mode", "parameters", "split", "thresholds", "uncertainty")
        },
        "seeds": seeds,
        "outputs": {
            name: hashlib.sha256(content.encode("utf-8")).hexdigest()
            for name, content in output.items()
        },
        "deviations": deviations,
    }
    validate_manifest(manifest, protocol)
    manifest_text = _json_text(manifest)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.mkdir()
    for name, content in output.items():
        _write_new(output_path / name, content)
    _write_new(output_path / "manifest.json", manifest_text)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="конфигурация в configs/experiments/")
    parser.add_argument("--out", type=Path, required=True, help="новый каталог в experiments/runs/")
    args = parser.parse_args(argv)
    try:
        run_experiment(args.config, args.out, root=Path.cwd())
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"Эксперимент остановлен: {exc}\n")
    print(f"Прогон завершён: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
