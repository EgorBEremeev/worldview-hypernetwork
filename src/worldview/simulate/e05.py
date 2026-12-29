"""E05: прогноз устойчивой формы при точном сохранении парной проекции."""

from collections import Counter
from itertools import combinations, product
from random import Random
from statistics import fmean

from .common import adjusted_level, bootstrap_indices, fold_seeds, is_stable, mean_effect


def relabel_histories(fixture, ids):
    """Переносит две истории из канонической нумерации в общий набор людей."""
    if len(ids) != 6 or len(set(ids)) != 6:
        raise ValueError("E05: нужны шесть различных идентификаторов")
    return tuple(
        tuple(tuple(sorted(ids[vertex - 1] for vertex in event)) for event in fixture[name])
        for name in ("A", "B")
    )


def event_marginals(events):
    """Индивидуальные участия и неупорядоченные пары с кратностями событий."""
    individuals = Counter()
    pairs = Counter()
    for event in events:
        ordered = tuple(sorted(event))
        if not ordered or len(set(ordered)) != len(ordered):
            raise ValueError("E05: событие должно содержать неповторяющихся участников")
        individuals.update(ordered)
        pairs.update(combinations(ordered, 2))
    return individuals, pairs


def history_features(triples, pair_observations, target_pair, target_triple):
    """X извлекается из парного окна, T — из отдельного окна троек."""
    target_pair = tuple(sorted(target_pair))
    target_triple = tuple(sorted(target_triple))
    pair_signal = any(tuple(sorted(pair)) == target_pair for pair in pair_observations)
    triple_signal = any(tuple(sorted(event)) == target_triple for event in triples)
    return int(pair_signal), int(triple_signal)


def _world(seed, parameters, fixture):
    observations = []
    retention = parameters["retention"]
    for j in range(parameters["pairs_per_world"]):
        source = seed * 1000 + 10 * j
        rng = Random(source)
        ids = list(range(6 * j, 6 * (j + 1)))
        rng.shuffle(ids)
        a, b = relabel_histories(fixture, ids)
        if event_marginals(a) != event_marginals(b) or not set(a).isdisjoint(b):
            raise ValueError("E05: нарушен контраст троек при равных маргиналах")
        target_pair = [ids[role - 1] for role in parameters["target_pair"]]
        neutral_pair = [ids[role - 1] for role in parameters["neutral_pair"]]
        target_triple = [ids[role - 1] for role in parameters["target_triple"]]
        pair_signal = rng.random() < parameters["pair_signal_probability"]
        prior = (target_pair if pair_signal else neutral_pair,)
        for i, events in enumerate((a, b), start=1):
            x, t = history_features(events, prior, target_pair, target_triple)
            if x != pair_signal or t != (i == 1):
                raise ValueError("E05: наблюдаемые признаки не восстановили заданный парный контраст")
            outcome_rng = Random(source + i)
            birth = outcome_rng.random()
            later = [outcome_rng.random() < retention["probability"] for _ in range(retention["windows"])]
            outcomes = {}
            for name, mechanism in parameters["mechanisms"].items():
                p = mechanism["intercept"] + mechanism["pair_coefficient"] * x + mechanism["triple_coefficient"] * t
                if not 0 <= p <= 1:
                    raise ValueError("E05: вероятность возникновения вне [0,1]")
                outcomes[name] = int(is_stable(birth < p, later, minimum_matches=retention["minimum"]))
            observations.append((x, t, outcomes))
    return observations


def _categories(x, t):
    return {"intercept_only": "all", "pair_only": str(x), "higher_order": f"{x},{t}"}


def _fit(train, mechanism, pseudocount):
    category_counts = {
        "intercept_only": {"all": [0, 0]},
        "pair_only": {str(x): [0, 0] for x in range(2)},
        "higher_order": {f"{x},{t}": [0, 0] for x, t in product(range(2), repeat=2)},
    }
    for world in train:
        for x, t, outcomes in world:
            for model, category in _categories(x, t).items():
                counts = category_counts[model][category]
                counts[0] += 1
                counts[1] += outcomes[mechanism]
    return {
        model: {
            category: {"n": n, "successes": s, "probability": (s + pseudocount) / (n + 2 * pseudocount)}
            for category, (n, s) in categories.items()
        }
        for model, categories in category_counts.items()
    }


def _panel_brier(world, models, mechanism):
    sums = dict.fromkeys(models, 0.0)
    for x, t, outcomes in world:
        for name, category in _categories(x, t).items():
            probability = models[name][category]["probability"]
            sums[name] += (probability - outcomes[mechanism]) ** 2
    return {name: score / len(world) for name, score in sums.items()}


def _status(result, thresholds, *, control):
    lower, upper = result["interval"]
    trivial = thresholds["trivial_brier_gain"]
    positive = thresholds["positive_brier_gain"]
    if control and lower > trivial:
        return "false_positive_gain"
    if not control and lower > positive:
        return "positive"
    if upper < -positive:
        return "negative"
    if lower >= -trivial and upper <= trivial:
        return "within_margin"
    return "inconclusive"


def _contrast(world_scores, left, right, bootstrap, settings, *, control, coverage):
    differences = [row[left] - row[right] for row in world_scores]
    result = mean_effect(differences, bootstrap, adjusted_level(settings["uncertainty"]))
    result.update(
        trivial_margin=settings["thresholds"]["trivial_brier_gain"],
        positive_margin=settings["thresholds"]["positive_brier_gain"],
        status=_status(result, settings["thresholds"], control=control) if coverage else "non_identifiable",
    )
    return result


def _coverage(worlds):
    counts = Counter()
    world_counts = Counter()
    for world in worlds:
        x_values = set()
        for x, t, _ in world:
            counts[f"{x},{t}"] += 1
            x_values.add(x)
        world_counts.update(x_values)
    return {
        "histories_by_features": {f"{x},{t}": counts[f"{x},{t}"] for x, t in product(range(2), repeat=2)},
        "worlds_by_pair_signal": {str(x): world_counts[x] for x in range(2)},
    }


def run(settings, registry):
    parameters = settings["parameters"]
    if parameters["roles"] != list(range(1, 7)):
        raise ValueError("E05: канонический пример требует роли 1…6")
    fixture = next(row["pairwise_equivalent_fixture"] for row in registry["experiments"] if row["id"] == "E05")
    train = [_world(seed, parameters, fixture) for seed in fold_seeds(settings["split"], "train")]
    holdout = [_world(seed, parameters, fixture) for seed in fold_seeds(settings["split"], "holdout")]
    bootstrap = bootstrap_indices(len(holdout), settings["uncertainty"])
    counts_train = _coverage(train)
    counts_holdout = _coverage(holdout)
    both_features_present = all(
        count > 0
        for counts in (counts_train, counts_holdout)
        for group in counts.values()
        for count in group.values()
    )
    summaries = {}
    contrasts = {}
    for mechanism in parameters["mechanisms"]:
        models = _fit(train, mechanism, parameters["smoothing_pseudocount_per_class"])
        scores = [_panel_brier(world, models, mechanism) for world in holdout]
        summaries[mechanism] = {
            "trained_models": models,
            "holdout_brier": {name: fmean(row[name] for row in scores) for name in models},
            "holdout_prevalence": fmean(fmean(row[2][mechanism] for row in world) for world in holdout),
        }
        contrasts[f"higher_order_gain_{mechanism}"] = _contrast(
            scores, "pair_only", "higher_order", bootstrap, settings,
            control=mechanism != "triple", coverage=both_features_present,
        )
        if mechanism == "pair":
            contrasts["pair_signal_gain"] = _contrast(
                scores, "intercept_only", "pair_only", bootstrap, settings,
                control=False, coverage=both_features_present,
            )
    return {
        "models": summaries,
        "coverage": {"train": counts_train, "holdout": counts_holdout},
        "controls": {
            "identical_pair_observations_within_matched_pair": True,
            "identical_triple_window_marginals_within_matched_pair": True,
            "different_target_triple_within_matched_pair": True,
        },
        "uncertainty": {"primary_contrasts": contrasts},
    }
