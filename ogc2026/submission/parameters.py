"""Configuration placeholders for the independent submission algorithm."""

from __future__ import annotations

from copy import deepcopy


DEFAULT_CONFIG: dict = {
    # Future option: how to decide block processing order.
    "block_order_strategy": None,
    # Future option: how to generate placement candidates.
    "candidate_generation_strategy": None,
    # Future option: maximum number of candidate locations to inspect.
    "max_candidate_positions": None,
    # Future option: time range to search when choosing ENTRY / EXIT times.
    "time_search_window": {
        "start_offset": None,
        "end_offset": None,
        "step": None,
    },
    # Future option: runtime split between construction and improvement.
    "time_budget_ratio": {
        "initial_solution": None,
        "improvement": None,
    },
    # Future option: iteration cap for improvement search.
    "max_iterations": None,
    # Future option: random seed for reproducible experiments.
    "random_seed": None,
    # Future option: objective-evaluation related settings.
    "objective_settings": {
        "mode": None,
        "notes": "TODO: define how the algorithm will evaluate and compare candidates.",
    },
}


def get_default_config(overrides: dict | None = None) -> dict:
    """
    Return a writable configuration dictionary for the new algorithm scaffold.

    Parameters
    ----------
    overrides : dict | None
        Optional user-supplied values to merge into the defaults.

    Returns
    -------
    dict
        Deep-copied configuration data safe to modify during one run.
    """
    config = deepcopy(DEFAULT_CONFIG)
    if overrides:
        _merge_dict(config, overrides)
    return config


def _merge_dict(base: dict, updates: dict) -> None:
    """Recursively merge updates into base."""
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge_dict(base[key], value)
            continue
        base[key] = value
