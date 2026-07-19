"""Objective computation helpers for partial and complete SolutionState values."""

from __future__ import annotations

from dataclasses import dataclass
import math

try:
    from .initial_solution import Assignment, AssignmentChange, SolutionState
except ImportError:  # pragma: no cover - direct script execution
    from initial_solution import Assignment, AssignmentChange, SolutionState


_CACHE_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class ObjectiveValue:
    """Full objective value for the currently assigned blocks in one state."""

    obj1: float
    obj2: float
    obj3: float
    objective: float
    w1: float
    w2: float
    w3: float
    bay_loads: tuple[float, ...]
    normalized_bay_loads: tuple[float, ...]
    assigned_block_count: int
    total_block_count: int
    is_complete: bool


@dataclass(frozen=True, slots=True)
class ObjectiveDelta:
    """Objective delta for one INSERT, REMOVE, or REPLACE AssignmentChange."""

    block_id: int
    change_type: str
    delta_obj1: float
    delta_obj2: float
    delta_obj3: float
    delta_objective: float
    old_tardiness: float
    new_tardiness: float
    old_preference_penalty: float
    new_preference_penalty: float
    before_obj2: float
    after_obj2: float
    affected_bay_ids: tuple[int, ...]
    before_bay_loads: tuple[float, ...]
    after_bay_loads: tuple[float, ...]
    w1: float
    w2: float
    w3: float


def compute_objective_value(
    prob_info: dict,
    state: SolutionState,
) -> ObjectiveValue:
    """
    Recompute the official objective from the current state assignments.

    Only currently assigned blocks contribute to obj1, obj3, and bay workloads.
    All bays still participate in obj2, including empty bays with workload 0.
    This function never mutates state.
    """
    n_bays, n_blocks = _validate_prob_info(prob_info)
    _validate_state_compatibility(prob_info, state)

    w1, w2, w3 = _get_weights(prob_info)
    bay_loads = [0.0] * n_bays
    obj1 = 0.0
    obj3 = 0.0

    for block_id, assignment in state.assignments.items():
        if block_id != assignment.block_id:
            raise AssertionError(
                f"state.assignments key {block_id} does not match Assignment.block_id {assignment.block_id}."
            )
        block_data = _get_block_data(prob_info, assignment.block_id)
        _validate_assignment_against_prob_info(prob_info, assignment)
        obj1 += _compute_tardiness(block_data, assignment)
        obj3 += _compute_preference_penalty(block_data, assignment.bay_id)
        bay_loads[assignment.bay_id] += _get_block_workload(block_data, assignment.block_id)

    normalized_bay_loads = _compute_normalized_bay_loads(prob_info, bay_loads)
    obj2 = _compute_obj2_from_normalized(normalized_bay_loads)
    _assert_bay_workloads_match_cache(state, bay_loads, n_bays)

    assigned_block_count = len(state.assignments)
    total_block_count = n_blocks
    objective = w1 * obj1 + w2 * obj2 + w3 * obj3

    return ObjectiveValue(
        obj1=float(obj1),
        obj2=float(obj2),
        obj3=float(obj3),
        objective=float(objective),
        w1=float(w1),
        w2=float(w2),
        w3=float(w3),
        bay_loads=tuple(float(load) for load in bay_loads),
        normalized_bay_loads=normalized_bay_loads,
        assigned_block_count=assigned_block_count,
        total_block_count=total_block_count,
        is_complete=(assigned_block_count == total_block_count),
    )


def compute_objective_delta(
    prob_info: dict,
    state: SolutionState,
    change: AssignmentChange,
) -> ObjectiveDelta:
    """
    Compute the objective delta of one AssignmentChange without scanning all blocks.

    The delta assumes the change is applied successfully. Feasibility checks are
    intentionally out of scope here and belong to the collision helpers.
    This function never mutates state.
    """
    n_bays, _ = _validate_prob_info(prob_info)
    _validate_state_compatibility(prob_info, state)
    change_type = _validate_change(prob_info, state, change)

    w1, w2, w3 = _get_weights(prob_info)
    block_data = _get_block_data(prob_info, change.block_id)
    block_workload = _get_block_workload(block_data, change.block_id)

    old_assignment = change.old_assignment
    new_assignment = change.new_assignment

    old_tardiness = _compute_tardiness(block_data, old_assignment)
    new_tardiness = _compute_tardiness(block_data, new_assignment)
    delta_obj1 = new_tardiness - old_tardiness

    old_preference_penalty = _compute_preference_penalty(
        block_data,
        old_assignment.bay_id if old_assignment is not None else None,
    )
    new_preference_penalty = _compute_preference_penalty(
        block_data,
        new_assignment.bay_id if new_assignment is not None else None,
    )
    delta_obj3 = new_preference_penalty - old_preference_penalty

    before_bay_loads_all = list(_get_state_bay_loads_tuple(state, n_bays))
    after_bay_loads_all = list(before_bay_loads_all)
    if old_assignment is not None:
        after_bay_loads_all[old_assignment.bay_id] -= block_workload
    if new_assignment is not None:
        after_bay_loads_all[new_assignment.bay_id] += block_workload

    before_obj2 = _compute_obj2_from_normalized(
        _compute_normalized_bay_loads(prob_info, before_bay_loads_all)
    )
    after_obj2 = _compute_obj2_from_normalized(
        _compute_normalized_bay_loads(prob_info, after_bay_loads_all)
    )
    delta_obj2 = after_obj2 - before_obj2

    delta_objective = w1 * delta_obj1 + w2 * delta_obj2 + w3 * delta_obj3
    affected_bay_ids = _get_affected_bay_ids(old_assignment, new_assignment)

    return ObjectiveDelta(
        block_id=change.block_id,
        change_type=change_type,
        delta_obj1=float(delta_obj1),
        delta_obj2=float(delta_obj2),
        delta_obj3=float(delta_obj3),
        delta_objective=float(delta_objective),
        old_tardiness=float(old_tardiness),
        new_tardiness=float(new_tardiness),
        old_preference_penalty=float(old_preference_penalty),
        new_preference_penalty=float(new_preference_penalty),
        before_obj2=float(before_obj2),
        after_obj2=float(after_obj2),
        affected_bay_ids=affected_bay_ids,
        before_bay_loads=tuple(before_bay_loads_all[bay_id] for bay_id in affected_bay_ids),
        after_bay_loads=tuple(after_bay_loads_all[bay_id] for bay_id in affected_bay_ids),
        w1=float(w1),
        w2=float(w2),
        w3=float(w3),
    )


def _validate_prob_info(prob_info: dict) -> tuple[int, int]:
    """Validate the minimum prob_info structure needed for objective computation."""
    if not isinstance(prob_info, dict):
        raise TypeError(f"prob_info must be a dict, got {type(prob_info).__name__}.")
    for key in ("blocks", "bays"):
        if key not in prob_info:
            raise ValueError(f"prob_info must contain '{key}'.")
        if not isinstance(prob_info[key], list):
            raise TypeError(f"prob_info['{key}'] must be a list, got {type(prob_info[key]).__name__}.")
    if len(prob_info["bays"]) == 0:
        raise ValueError("prob_info['bays'] must not be empty.")
    weights = prob_info.get("weights", {})
    if not isinstance(weights, dict):
        raise TypeError(f"prob_info['weights'] must be a dict, got {type(weights).__name__}.")
    return len(prob_info["bays"]), len(prob_info["blocks"])


def _validate_state_compatibility(prob_info: dict, state: SolutionState) -> None:
    """Validate that state matches the index ranges described by prob_info."""
    if not isinstance(state, SolutionState):
        raise TypeError(f"state must be a SolutionState, got {type(state).__name__}.")
    if len(state.prob_info["blocks"]) != len(prob_info["blocks"]):
        raise ValueError("state.prob_info and prob_info disagree on the number of blocks.")
    if len(state.prob_info["bays"]) != len(prob_info["bays"]):
        raise ValueError("state.prob_info and prob_info disagree on the number of bays.")


def _get_weights(prob_info: dict) -> tuple[float, float, float]:
    """Return the objective weights, defaulting to 1.0 as in the official checker."""
    weights = prob_info.get("weights", {})
    return (
        float(weights.get("w1", 1.0)),
        float(weights.get("w2", 1.0)),
        float(weights.get("w3", 1.0)),
    )


def _get_block_data(prob_info: dict, block_id: int) -> dict:
    """Return one block dict after validating block_id as an index."""
    _validate_plain_int("block_id", block_id)
    if not 0 <= block_id < len(prob_info["blocks"]):
        raise ValueError(f"block_id {block_id} is out of range.")
    return prob_info["blocks"][block_id]


def _validate_bay_id(prob_info: dict, bay_id: int) -> None:
    """Validate that bay_id is an integer index into prob_info['bays'].""" 
    _validate_plain_int("bay_id", bay_id)
    if not 0 <= bay_id < len(prob_info["bays"]):
        raise ValueError(f"bay_id {bay_id} is out of range.")


def _validate_assignment_against_prob_info(prob_info: dict, assignment: Assignment) -> None:
    """Validate only the fields needed for objective math."""
    if not isinstance(assignment, Assignment):
        raise TypeError(f"assignment must be an Assignment, got {type(assignment).__name__}.")
    _get_block_data(prob_info, assignment.block_id)
    _validate_bay_id(prob_info, assignment.bay_id)
    _validate_plain_int("entry_time", assignment.entry_time)
    _validate_plain_int("exit_time", assignment.exit_time)
    if assignment.entry_time >= assignment.exit_time:
        raise ValueError(
            f"entry_time must be smaller than exit_time for block_id {assignment.block_id}."
        )


def _validate_change(prob_info: dict, state: SolutionState, change: AssignmentChange) -> str:
    """Validate one AssignmentChange against the current state and return its type."""
    if not isinstance(change, AssignmentChange):
        raise TypeError(f"change must be an AssignmentChange, got {type(change).__name__}.")
    _get_block_data(prob_info, change.block_id)

    old_assignment = change.old_assignment
    new_assignment = change.new_assignment
    if old_assignment is None and new_assignment is None:
        raise ValueError("AssignmentChange cannot have both old_assignment and new_assignment set to None.")

    if old_assignment is not None:
        _validate_assignment_against_prob_info(prob_info, old_assignment)
        if old_assignment.block_id != change.block_id:
            raise ValueError("old_assignment.block_id must match change.block_id.")
    if new_assignment is not None:
        _validate_assignment_against_prob_info(prob_info, new_assignment)
        if new_assignment.block_id != change.block_id:
            raise ValueError("new_assignment.block_id must match change.block_id.")

    current_assignment = state.assignments.get(change.block_id)

    if old_assignment is None:
        if current_assignment is not None:
            raise ValueError(f"Cannot INSERT block_id {change.block_id}: it is already assigned.")
        return "INSERT"

    if new_assignment is None:
        if current_assignment is None:
            raise ValueError(f"Cannot REMOVE block_id {change.block_id}: it is not assigned.")
        if current_assignment != old_assignment:
            raise ValueError(
                f"Cannot REMOVE block_id {change.block_id}: current assignment does not match old_assignment."
            )
        return "REMOVE"

    if old_assignment.block_id != new_assignment.block_id:
        raise ValueError("REPLACE requires old_assignment.block_id == new_assignment.block_id.")
    if current_assignment is None:
        raise ValueError(f"Cannot REPLACE block_id {change.block_id}: it is not assigned.")
    if current_assignment != old_assignment:
        raise ValueError(
            f"Cannot REPLACE block_id {change.block_id}: current assignment does not match old_assignment."
        )
    return "REPLACE"


def _compute_tardiness(block_data: dict, assignment: Assignment | None) -> float:
    """Return max(0, exit_time - due_date) for one assignment, or 0 if unassigned."""
    if assignment is None:
        return 0.0
    due_date = block_data.get("due_date")
    if not isinstance(due_date, (int, float)):
        raise TypeError(f"due_date for block_id {assignment.block_id} must be numeric.")
    return max(0.0, float(assignment.exit_time) - float(due_date))


def _get_block_workload(block_data: dict, block_id: int) -> float:
    """Return the numeric workload stored for one block."""
    if "workload" not in block_data:
        raise ValueError(f"prob_info['blocks'][{block_id}] is missing 'workload'.")
    workload = block_data["workload"]
    if not isinstance(workload, (int, float)):
        raise TypeError(f"workload for block_id {block_id} must be numeric.")
    return float(workload)


def _compute_preference_penalty(block_data: dict, bay_id: int | None) -> float:
    """Return the official bay preference penalty for one assigned block."""
    if bay_id is None:
        return 0.0
    preferences = block_data.get("bay_preferences")
    if not isinstance(preferences, list) or not preferences:
        raise ValueError("block_data['bay_preferences'] must be a non-empty list.")
    if not 0 <= bay_id < len(preferences):
        raise ValueError(f"bay_id {bay_id} is out of range for bay_preferences.")
    max_preference = max(float(value) for value in preferences)
    return max_preference - float(preferences[bay_id])


def _get_bay_areas(prob_info: dict) -> tuple[float, ...]:
    """Return one area per bay, validating positive bay dimensions."""
    areas: list[float] = []
    for bay_id, bay_data in enumerate(prob_info["bays"]):
        if "width" not in bay_data or "height" not in bay_data:
            raise ValueError(f"prob_info['bays'][{bay_id}] must contain 'width' and 'height'.")
        width = float(bay_data["width"])
        height = float(bay_data["height"])
        area = width * height
        if area <= 0:
            raise ValueError(f"Bay {bay_id} must have positive area, got {area}.")
        areas.append(area)
    return tuple(areas)


def _compute_normalized_bay_loads(prob_info: dict, bay_loads: list[float] | tuple[float, ...]) -> tuple[float, ...]:
    """Return normalized bay workloads using the official avg_area / area_j factors."""
    bay_areas = _get_bay_areas(prob_info)
    if len(bay_loads) != len(bay_areas):
        raise ValueError("bay_loads length must match the number of bays.")
    avg_area = sum(bay_areas) / len(bay_areas)
    return tuple((avg_area / bay_areas[bay_id]) * float(bay_loads[bay_id]) for bay_id in range(len(bay_areas)))


def _compute_obj2_from_normalized(normalized_bay_loads: tuple[float, ...]) -> float:
    """Return the official floored maximum pairwise normalized workload difference."""
    if len(normalized_bay_loads) <= 1:
        return 0.0
    return float(math.floor(max(normalized_bay_loads) - min(normalized_bay_loads)))


def _get_state_bay_loads_tuple(state: SolutionState, n_bays: int) -> tuple[float, ...]:
    """Return bay workload cache values for all bays, treating missing keys as 0."""
    return tuple(float(state.bay_workloads.get(bay_id, 0.0)) for bay_id in range(n_bays))


def _assert_bay_workloads_match_cache(
    state: SolutionState,
    recomputed_bay_loads: list[float],
    n_bays: int,
) -> None:
    """Raise if the cached bay workloads disagree with independent recomputation."""
    cached_bay_loads = _get_state_bay_loads_tuple(state, n_bays)
    mismatches: list[str] = []
    for bay_id, (cached, recomputed) in enumerate(zip(cached_bay_loads, recomputed_bay_loads)):
        if not math.isclose(cached, recomputed, rel_tol=0.0, abs_tol=_CACHE_TOLERANCE):
            mismatches.append(f"bay {bay_id}: cached={cached}, recomputed={recomputed}")
    if mismatches:
        mismatch_text = "; ".join(mismatches)
        raise AssertionError(f"state.bay_workloads does not match recomputed bay loads: {mismatch_text}")


def _get_affected_bay_ids(
    old_assignment: Assignment | None,
    new_assignment: Assignment | None,
) -> tuple[int, ...]:
    """Return the sorted bay ids touched by one change."""
    affected = set()
    if old_assignment is not None:
        affected.add(old_assignment.bay_id)
    if new_assignment is not None:
        affected.add(new_assignment.bay_id)
    return tuple(sorted(affected))


def _validate_plain_int(name: str, value) -> None:
    """Validate that one field is stored as a plain Python int."""
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")


__all__ = [
    "ObjectiveDelta",
    "ObjectiveValue",
    "compute_objective_delta",
    "compute_objective_value",
]
