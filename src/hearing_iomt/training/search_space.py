from __future__ import annotations

import hashlib
import itertools
import math
import random
from collections.abc import Mapping, Sequence
from typing import Any

from .tuning import assert_equal_tuning_budget


class SearchSpaceError(ValueError):
    pass


def _model_seed(random_state: int, model_name: str) -> int:
    payload = f"{random_state}:{model_name}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _sample_one_distribution(specification: Mapping[str, Any], rng: random.Random) -> float:
    distribution = str(specification.get("type", "")).strip().casefold()
    low = specification.get("low")
    high = specification.get("high")
    if distribution != "log_float" or not isinstance(low, (int, float)) or not isinstance(
        high, (int, float)
    ):
        raise SearchSpaceError(f"unsupported distribution specification: {specification}")
    if not 0 < float(low) < float(high):
        raise SearchSpaceError(f"log_float requires 0 < low < high: {specification}")
    return math.exp(rng.uniform(math.log(float(low)), math.log(float(high))))


def sample_parameter_candidates(
    search_space: Mapping[str, Any],
    *,
    budget: int,
    random_state: int,
    model_name: str,
) -> list[dict[str, Any]]:

    if budget < 1 or not search_space:
        raise SearchSpaceError("budget and search_space must be non-empty")
    discrete: dict[str, Sequence[Any]] = {}
    distributions: dict[str, Mapping[str, Any]] = {}
    for name, values in search_space.items():
        if isinstance(values, list):
            if not values:
                raise SearchSpaceError(f"{model_name}.{name} has no choices")
            discrete[name] = values
        elif isinstance(values, Mapping):
            distributions[name] = values
        else:
            raise SearchSpaceError(f"{model_name}.{name} is not a choice list or distribution")

    names = tuple(discrete)
    combinations = math.prod(len(discrete[name]) for name in names)
    if combinations < budget:
        raise SearchSpaceError(
            f"{model_name} has only {combinations} discrete combinations for budget {budget}"
        )
    rng = random.Random(_model_seed(random_state, model_name))
    selected_indices = rng.sample(range(combinations), budget)
    all_values = itertools.product(*(discrete[name] for name in names))
    selected_set = set(selected_indices)
    selected_rows = [values for index, values in enumerate(all_values) if index in selected_set]
    rng.shuffle(selected_rows)

    candidates: list[dict[str, Any]] = []
    for values in selected_rows:
        candidate = dict(zip(names, values, strict=True))
        for name, distribution in distributions.items():
            candidate[name] = _sample_one_distribution(distribution, rng)
        candidates.append(candidate)
    return candidates


def _reference_value_is_allowed(value: Any, specification: Any) -> bool:
    if isinstance(specification, list):
        return value in specification
    if isinstance(specification, Mapping):
        distribution = str(specification.get("type", "")).strip().casefold()
        if distribution != "log_float" or not isinstance(value, (int, float)):
            return False
        return float(specification["low"]) <= float(value) <= float(specification["high"])
    return False


def sample_parameter_candidates_with_reference(
    search_space: Mapping[str, Any],
    *,
    reference: Mapping[str, Any],
    budget: int,
    random_state: int,
    model_name: str,
) -> list[dict[str, Any]]:

    if set(reference) != set(search_space):
        missing = sorted(set(search_space) - set(reference))
        extra = sorted(set(reference) - set(search_space))
        raise SearchSpaceError(
            f"{model_name} reference keys do not match search space; "
            f"missing={missing}, extra={extra}"
        )
    invalid = [
        name
        for name, value in reference.items()
        if not _reference_value_is_allowed(value, search_space[name])
    ]
    if invalid:
        raise SearchSpaceError(
            f"{model_name} reference values are outside the declared space: {invalid}"
        )
    if budget < 1:
        raise SearchSpaceError("budget must be at least one")
    if budget == 1:
        return [dict(reference)]

    sampled = sample_parameter_candidates(
        search_space,
        budget=budget,
        random_state=random_state,
        model_name=model_name,
    )
    alternatives = [candidate for candidate in sampled if candidate != dict(reference)]
    if len(alternatives) < budget - 1:
        raise SearchSpaceError(
            f"{model_name} cannot provide {budget - 1} unique non-reference alternatives"
        )
    candidates = [dict(reference), *alternatives[: budget - 1]]
    fingerprints = {repr(sorted(candidate.items())) for candidate in candidates}
    if len(candidates) != budget or len(fingerprints) != budget:
        raise SearchSpaceError(f"{model_name} failed to produce {budget} unique candidates")
    return candidates


def build_equal_budget_candidates(
    search_spaces: Mapping[str, Mapping[str, Any]],
    *,
    model_names: Sequence[str],
    budget: int,
    random_state: int,
) -> dict[str, list[dict[str, Any]]]:

    missing = set(model_names) - set(search_spaces)
    if missing:
        raise SearchSpaceError(f"missing model search spaces: {sorted(missing)}")
    candidates = {
        name: sample_parameter_candidates(
            search_spaces[name],
            budget=budget,
            random_state=random_state,
            model_name=name,
        )
        for name in model_names
    }
    assert_equal_tuning_budget(candidates)
    return candidates
