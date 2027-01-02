"""Структурная проверка контракта 1.0; не удостоверяет научные выводы."""

import math
import re
from pathlib import Path, PurePosixPath

import yaml


class _UniqueSafeLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    loader.flatten_mapping(node)
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in result
        except TypeError as exc:
            raise ValueError("Ключ отображения должен быть скалярным") from exc
        if duplicate:
            raise ValueError(f"Повтор ключа {key!r}, строка {key_node.start_mark.line + 1}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueSafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def load_document(path):
    """Загрузить UTF-8 YAML или JSON безопасным загрузчиком с контролем ключей."""
    try:
        with Path(path).open(encoding="utf-8") as source:
            document = yaml.load(source, Loader=_UniqueSafeLoader)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Не удалось загрузить {path}: {exc}") from exc
    _finite(document, "document")
    return document


def _fail(path, message):
    raise ValueError(f"{path}: {message}")


def _finite(value, path, active=None):
    if active is None:
        active = set()
    if isinstance(value, float) and not math.isfinite(value):
        _fail(path, "число должно быть конечным")
    if isinstance(value, (dict, list)):
        if id(value) in active:
            _fail(path, "циклическая ссылка")
        active.add(id(value))
        try:
            if isinstance(value, dict):
                for key, child in value.items():
                    if not isinstance(key, str):
                        _fail(path, "ключи должны быть строками")
                    _finite(child, f"{path}.{key}", active)
            else:
                for index, child in enumerate(value):
                    _finite(child, f"{path}[{index}]", active)
        finally:
            active.remove(id(value))
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        _fail(path, "допускаются только типы JSON")


def _dict(value, path):
    if not isinstance(value, dict):
        _fail(path, "требуется словарь")
    return value


def _text(value, path):
    if not isinstance(value, str) or not value.strip():
        _fail(path, "требуется непустая строка")
    return value


def _strings(value, path, *, empty=False):
    if not isinstance(value, list) or (not value and not empty):
        _fail(path, "требуется список строк" + ("" if empty else " с элементами"))
    for i, item in enumerate(value):
        _text(item, f"{path}[{i}]")
    return value


def _version(doc):
    if doc.get("schema_version") != "1.0":
        _fail("schema_version", "ожидается строка '1.0'")


def _unique(values, path):
    if len(set(values)) != len(values):
        _fail(path, "повтор идентификатора")


def validate_registry(document):
    """Проверить структуру реестра и ссылки гипотез на эксперименты."""
    _finite(document, "registry")
    doc = _dict(document, "registry")
    _version(doc)
    for field in ("program_version", "language", "date", "status", "title"):
        _text(doc.get(field), field)
    if doc["status"] not in {"proposed", "frozen", "retired"}:
        _fail("status", "неизвестный статус")
    for field in ("documents", "premise", "common_design"):
        _dict(doc.get(field), field)
    levels = _dict(doc.get("evidence_levels"), "evidence_levels")
    if set(levels) != set("ABCDE"):
        _fail("evidence_levels", "ожидаются уровни A–E")
    for key, value in levels.items():
        _text(value, f"evidence_levels.{key}")
    direction = doc.get("direction")
    if direction is not None:
        if not re.fullmatch(r"[a-z][a-z0-9-]+", _text(direction, "direction")):
            _fail("direction", "неверный идентификатор направления")
        registry_path = _text(doc.get("registry_path"), "registry_path")
        _path(registry_path, "registry_path")
        if not registry_path.startswith("docs/program/") or not registry_path.endswith(".yaml"):
            _fail("registry_path", "ожидается YAML-реестр в docs/program")
    hypotheses, experiments = doc.get("hypotheses"), doc.get("experiments")
    for items, name, pattern in ((hypotheses, "hypotheses", r"H\d{2}"), (experiments, "experiments", r"E\d{2}")):
        if not isinstance(items, list) or not items:
            _fail(name, "требуется непустой список")
        ids = []
        for i, item in enumerate(items):
            item = _dict(item, f"{name}[{i}]")
            ident = _text(item.get("id"), f"{name}[{i}].id")
            if not re.fullmatch(pattern, ident):
                _fail(f"{name}[{i}].id", "неверный идентификатор")
            ids.append(ident)
            for field in ("title", "status"):
                _text(item.get(field), f"{ident}.{field}")
            if item["status"] not in {"proposed", "frozen", "retired"}:
                _fail(f"{ident}.status", "неизвестный статус")
        _unique(ids, name)
        expected = {f"{pattern[0]}{i:02}" for i in range(1, 12 if name == "hypotheses" else 13)}
        # Historical registry retains its exact original contract. Active versioned
        # registries are checked against the declared sets and global uniqueness
        # by tools/verify_program.py.
        if direction is None and set(ids) != expected:
            _fail(name, "состав идентификаторов не соответствует каноническому реестру 1.0")
    eids = {e["id"] for e in experiments}
    for h in hypotheses:
        for field in ("kind", "statement", "null_or_competitor", "observable", "qualification", "negative_or_limiting_result"):
            _text(h.get(field), f"{h['id']}.{field}")
        refs = _strings(h.get("experiments"), f"{h['id']}.experiments")
        _unique(refs, f"{h['id']}.experiments")
        if not set(refs) <= eids:
            _fail(f"{h['id']}.experiments", "ссылка на отсутствующий эксперимент")
    for e in experiments:
        _text(e.get("primary_outcome"), f"{e['id']}.primary_outcome")
        lev = _strings(e.get("levels"), f"{e['id']}.levels")
        _unique(lev, f"{e['id']}.levels")
        if not set(lev) <= set(levels):
            _fail(f"{e['id']}.levels", "неизвестный уровень")
        for field in ("inputs", "expected", "synthetic_grid", "pairwise_equivalent_fixture"):
            if field in e:
                _dict(e[field], f"{e['id']}.{field}")
        for field in ("controls", "comparators", "scenarios", "secondary_outcomes", "observation_process"):
            if field in e:
                _strings(e[field], f"{e['id']}.{field}")
        if e["id"] == "E01":
            for field, names in (("inputs", ("N", "q", "K_star", "eta")),
                                 ("expected", ("single_J", "single_v", "two_group_J", "two_group_v"))):
                values = _dict(e.get(field), f"E01.{field}")
                for name in names:
                    value = values.get(name)
                    if type(value) not in (int, float) or value < 0:
                        _fail(f"E01.{field}.{name}", "требуется неотрицательное число")
            if e["inputs"]["K_star"] <= 0:
                _fail("E01.inputs.K_star", "эталон должен быть положительным")
            if type(e["inputs"]["N"]) is not int:
                _fail("E01.inputs.N", "требуется целое число")
            if not 0 <= e["inputs"]["eta"] <= 1:
                _fail("E01.inputs.eta", "ожидается значение от 0 до 1")
        if e["id"] == "E02":
            inputs = _dict(e.get("inputs"), "E02.inputs")
            _strings(inputs.get("source_ids"), "E02.inputs.source_ids")
            for field in ("original_parameters", "fitting_interval"):
                if field not in inputs:
                    _fail(f"E02.inputs.{field}", "отсутствует; неизвестное записывается null")
    referenced = {ref for h in hypotheses for ref in h["experiments"]}
    if eids != referenced:
        _fail("experiments", "эксперимент не связан ни с одной гипотезой")


def validate_protocol(document, registry):
    """Проверить замороженный протокол и его согласованность с реестром."""
    validate_registry(registry)
    _finite(document, "protocol")
    doc = _dict(document, "protocol")
    _version(doc)
    if registry.get("direction") is not None:
        for field, key in (("program_direction", "direction"), ("program_version", "program_version"), ("registry_path", "registry_path")):
            if doc.get(field) != registry[key]:
                _fail(field, "не соответствует выбранной версии реестра")
    for field in ("experiment_id", "protocol_version", "status", "evidence_level", "primary_outcome", "predictor", "split", "uncertainty", "interpretation_limits"):
        _text(doc.get(field), field)
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", doc["protocol_version"]):
        _fail("protocol_version", "ожидаются три числовые компоненты через точку")
    if doc["status"] != "frozen":
        _fail("status", "для запуска требуется frozen")
    for field in ("hypothesis_ids", "null_models", "alternative_models", "eligible_data", "exclusions", "negative_controls"):
        _strings(doc.get(field), field)
    _unique(doc["hypothesis_ids"], "hypothesis_ids")
    _dict(doc.get("parameters"), "parameters")
    experiments = {e["id"]: e for e in registry["experiments"]}
    hypotheses = {h["id"]: h for h in registry["hypotheses"]}
    experiment = experiments.get(doc["experiment_id"])
    if experiment is None:
        _fail("experiment_id", "эксперимент отсутствует в реестре")
    if doc["evidence_level"] not in experiment["levels"]:
        _fail("evidence_level", "уровень не указан для эксперимента")
    for ident in doc["hypothesis_ids"]:
        if ident not in hypotheses or doc["experiment_id"] not in hypotheses[ident]["experiments"]:
            _fail("hypothesis_ids", f"{ident} не связана с экспериментом в реестре")


def _path(value, label):
    _text(value, label)
    p = PurePosixPath(value)
    if "\\" in value or p.is_absolute() or ":" in value or any(part in (".", "..", "") for part in value.split("/")):
        _fail(label, "требуется нормализованный относительный POSIX-путь")


def _hash(value, label, size=64):
    if not isinstance(value, str) or not re.fullmatch(rf"[0-9a-f]{{{size}}}", value):
        _fail(label, f"ожидается {size} строчных шестнадцатеричных символов")


def validate_manifest(document, protocol):
    """Проверить описание завершённого прогона без доступа к файлам."""
    _finite(document, "manifest")
    doc, protocol = _dict(document, "manifest"), _dict(protocol, "protocol")
    _version(doc)
    for field in ("run_id", "experiment_id", "protocol_version", "evidence_level", "data_kind"):
        _text(doc.get(field), field)
    for field in ("experiment_id", "protocol_version", "evidence_level"):
        if doc[field] != protocol.get(field):
            _fail(field, "не соответствует протоколу")
    if doc["data_kind"] != "synthetic":
        _fail("data_kind", "в этом цикле ожидается synthetic")
    code = _dict(doc.get("code"), "code")
    _hash(code.get("commit"), "code.commit", 40)
    _hash(code.get("sha256"), "code.sha256")
    _text(code.get("version"), "code.version")
    for field in ("inputs", "outputs"):
        values = _dict(doc.get(field), field)
        if not values:
            _fail(field, "требуется непустой словарь")
        for path, digest in values.items():
            _path(path, field)
            _hash(digest, f"{field}.{path}")
    inputs, outputs = doc["inputs"], doc["outputs"]
    registry_path = protocol.get("registry_path", "docs/program/worldview-hypernetwork-hypotheses-v1.0.yaml")
    _path(registry_path, "registry_path")
    if not registry_path.startswith("docs/program/") or not registry_path.endswith(".yaml"):
        _fail("registry_path", "ожидается YAML-реестр в docs/program")
    if not any(p.startswith("configs/experiments/") for p in inputs) or not any(p.startswith("hypotheses/protocols/") for p in inputs) or registry_path not in inputs:
        _fail("inputs", "нужны конфигурация, протокол и канонический реестр")
    if not {"results.json", "run.log"} <= outputs.keys():
        _fail("outputs", "нужны results.json и run.log")
    if any(PurePosixPath(p).name in {"manifest.json", "manifest.yaml", "manifest.yml"} for p in outputs):
        _fail("outputs", "манифест не должен содержать собственный хеш")
    environment = _dict(doc.get("environment"), "environment")
    for field in ("python", "platform"):
        _text(environment.get(field), f"environment.{field}")
    _dict(doc.get("parameters"), "parameters")
    seeds = doc.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(type(seed) is not int or seed < 0 for seed in seeds):
        _fail("seeds", "требуется непустой список неотрицательных целых")
    _strings(doc.get("deviations"), "deviations", empty=True)
