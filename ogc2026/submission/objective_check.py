"""Verification script for objective value and single-change objective delta."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import time

try:
    from .collision import evaluate_final_candidate_feasibility
    from .initial_solution import Assignment, AssignmentChange, SolutionState, generate_candidate_placements
    from .objective import compute_objective_delta, compute_objective_value
except ImportError:  # pragma: no cover - direct script execution
    from collision import evaluate_final_candidate_feasibility
    from initial_solution import Assignment, AssignmentChange, SolutionState, generate_candidate_placements
    from objective import compute_objective_delta, compute_objective_value


DEFAULT_PROBLEM_PATH = Path(__file__).resolve().parents[2] / "train" / "prob_1.json"
FLOAT_TOLERANCE = 1e-9


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for objective verification."""
    parser = argparse.ArgumentParser(description="Verify objective value and objective delta computations.")
    parser.add_argument(
        "--problem",
        default=str(DEFAULT_PROBLEM_PATH),
        help="Path to a problem JSON file used for the prob_1-style verification.",
    )
    parser.add_argument(
        "--prob-blocks",
        type=int,
        default=10,
        help="Number of deterministic blocks to place when building the partial prob_1 state.",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=500,
        help="Maximum number of candidate placements to scan per block while building the partial prob_1 state.",
    )
    parser.add_argument(
        "--perf-repeat",
        type=int,
        default=20000,
        help="Number of repeated calls used for the rough timing comparison.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print per-test details.")
    return parser.parse_args()


def load_problem(problem_path: Path) -> dict:
    """Load one problem JSON file."""
    with problem_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def make_state_snapshot(state: SolutionState) -> tuple[dict[int, Assignment], dict[int, frozenset[int]], dict[int, int | float]]:
    """Capture the minimal state view used for mutation checks."""
    return (
        dict(state.assignments),
        {bay_id: frozenset(block_ids) for bay_id, block_ids in state.bay_blocks.items()},
        dict(state.bay_workloads),
    )


def require(condition: bool, message: str) -> None:
    """Raise AssertionError with a readable message when a check fails."""
    if not condition:
        raise AssertionError(message)


def assert_close(actual: float, expected: float, label: str, tol: float = FLOAT_TOLERANCE) -> None:
    """Assert two numeric values are equal within a small absolute tolerance."""
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=tol):
        raise AssertionError(f"{label}: expected {expected}, got {actual}")


def assert_state_unchanged(before_snapshot, state: SolutionState, label: str) -> None:
    """Assert that state snapshots match exactly."""
    after_snapshot = make_state_snapshot(state)
    if after_snapshot != before_snapshot:
        raise AssertionError(f"{label}: state changed unexpectedly.")


def square_layers() -> list[dict]:
    """Return two simple orientations for a 1x1 square block."""
    return [
        {"orientation": 0, "layers": [[[0, 0], [1, 0], [1, 1], [0, 1]]]},
        {"orientation": 1, "layers": [[[0, 0], [1, 0], [1, 1], [0, 1]]]},
    ]


def make_block(
    *,
    release_time: int,
    processing_time: int,
    due_date: int,
    workload: int | float,
    bay_preferences: list[int | float],
) -> dict:
    """Build one minimal block dict accepted by SolutionState and the objective code."""
    return {
        "shape": square_layers(),
        "release_time": release_time,
        "processing_time": processing_time,
        "due_date": due_date,
        "workload": workload,
        "bay_preferences": list(bay_preferences),
    }


def make_equal_bay_prob(weights: dict | None = None) -> dict:
    """Return a compact 2-bay synthetic instance with equal bay areas."""
    prob_info = {
        "name": "synthetic_equal_bay",
        "bays": [
            {"width": 10, "height": 10},
            {"width": 10, "height": 10},
        ],
        "blocks": [
            make_block(release_time=0, processing_time=5, due_date=10, workload=4, bay_preferences=[9, 3]),
            make_block(release_time=0, processing_time=4, due_date=6, workload=3, bay_preferences=[5, 8]),
            make_block(release_time=0, processing_time=3, due_date=8, workload=2, bay_preferences=[7, 7]),
            make_block(release_time=0, processing_time=2, due_date=12, workload=1, bay_preferences=[4, 4]),
        ],
    }
    if weights is not None:
        prob_info["weights"] = dict(weights)
    return prob_info


def make_floor_boundary_prob() -> dict:
    """Return a 2-bay synthetic instance that crosses a math.floor boundary."""
    return {
        "name": "synthetic_floor_boundary",
        "bays": [
            {"width": 10, "height": 10},
            {"width": 10, "height": 10},
        ],
        "blocks": [
            make_block(release_time=0, processing_time=5, due_date=20, workload=4.9, bay_preferences=[1, 1]),
            make_block(release_time=0, processing_time=5, due_date=20, workload=0.2, bay_preferences=[1, 1]),
        ],
    }


def make_single_bay_prob() -> dict:
    """Return a 1-bay synthetic instance used to verify obj2 == 0."""
    return {
        "name": "synthetic_single_bay",
        "bays": [{"width": 10, "height": 10}],
        "blocks": [
            make_block(release_time=0, processing_time=3, due_date=5, workload=6, bay_preferences=[10]),
            make_block(release_time=0, processing_time=3, due_date=9, workload=4, bay_preferences=[10]),
        ],
    }


def make_assignment(
    block_id: int,
    bay_id: int,
    *,
    entry_time: int,
    exit_time: int,
    x: int = 0,
    y: int = 0,
    orient_idx: int = 0,
) -> Assignment:
    """Create one Assignment with explicit timing."""
    return Assignment(
        block_id=block_id,
        bay_id=bay_id,
        orient_idx=orient_idx,
        x=x,
        y=y,
        entry_time=entry_time,
        exit_time=exit_time,
    )


def build_state(prob_info: dict, assignments: list[Assignment]) -> SolutionState:
    """Create a SolutionState from a list of assignments."""
    state = SolutionState(prob_info)
    for assignment in assignments:
        state.add_assignment(assignment)
    state.validate_internal_state()
    return state


def run_compute_value_with_immutability_check(prob_info: dict, state: SolutionState, label: str):
    """Compute the full objective while asserting the state remains unchanged."""
    before_snapshot = make_state_snapshot(state)
    value = compute_objective_value(prob_info, state)
    assert_state_unchanged(before_snapshot, state, f"{label} compute_objective_value")
    return value


def run_compute_delta_with_immutability_check(
    prob_info: dict,
    state: SolutionState,
    change: AssignmentChange,
    label: str,
):
    """Compute the delta while asserting the state remains unchanged."""
    before_snapshot = make_state_snapshot(state)
    delta = compute_objective_delta(prob_info, state, change)
    assert_state_unchanged(before_snapshot, state, f"{label} compute_objective_delta")
    return delta


def check_delta_matches_recomputation(
    prob_info: dict,
    state: SolutionState,
    change: AssignmentChange,
    label: str,
) -> dict[str, float]:
    """Verify that full recomputation differences match the fast delta exactly."""
    before_snapshot = make_state_snapshot(state)
    before_value = run_compute_value_with_immutability_check(prob_info, state, f"{label} before")
    delta = run_compute_delta_with_immutability_check(prob_info, state, change, f"{label} delta")

    state.apply_change(change)
    state.validate_internal_state()
    after_value = run_compute_value_with_immutability_check(prob_info, state, f"{label} after")

    assert_close(after_value.obj1 - before_value.obj1, delta.delta_obj1, f"{label} delta_obj1")
    assert_close(after_value.obj2 - before_value.obj2, delta.delta_obj2, f"{label} delta_obj2")
    assert_close(after_value.obj3 - before_value.obj3, delta.delta_obj3, f"{label} delta_obj3")
    assert_close(
        after_value.objective - before_value.objective,
        delta.delta_objective,
        f"{label} delta_objective",
    )

    state.undo_change(change)
    state.validate_internal_state()
    assert_state_unchanged(before_snapshot, state, f"{label} undo_change")

    return {
        "delta_obj1": delta.delta_obj1,
        "delta_obj2": delta.delta_obj2,
        "delta_obj3": delta.delta_obj3,
        "delta_objective": delta.delta_objective,
    }


def run_synthetic_tests(verbose: bool) -> dict:
    """Run focused synthetic tests for full objective and delta correctness."""
    executed: list[str] = []

    def mark(name: str) -> None:
        executed.append(name)
        if verbose:
            print(f"[synthetic] PASS - {name}")

    base_prob = make_equal_bay_prob()
    empty_state = build_state(base_prob, [])
    empty_value = run_compute_value_with_immutability_check(base_prob, empty_state, "empty_state")
    assert_close(empty_value.obj1, 0.0, "empty_state obj1")
    assert_close(empty_value.obj2, 0.0, "empty_state obj2")
    assert_close(empty_value.obj3, 0.0, "empty_state obj3")
    assert_close(empty_value.objective, 0.0, "empty_state objective")
    require(empty_value.assigned_block_count == 0, "empty_state assigned_block_count mismatch")
    require(empty_value.total_block_count == 4, "empty_state total_block_count mismatch")
    require(empty_value.is_complete is False, "empty_state is_complete must be False")
    mark("empty state objective")

    single_assignment = make_assignment(0, 0, entry_time=0, exit_time=5)
    partial_state = build_state(base_prob, [single_assignment])
    partial_value = run_compute_value_with_immutability_check(base_prob, partial_state, "partial_state")
    assert_close(partial_value.obj1, 0.0, "partial_state obj1")
    assert_close(partial_value.obj2, 4.0, "partial_state obj2")
    assert_close(partial_value.obj3, 0.0, "partial_state obj3")
    require(partial_value.assigned_block_count == 1, "partial_state assigned_block_count mismatch")
    require(partial_value.total_block_count == 4, "partial_state total_block_count mismatch")
    require(partial_value.is_complete is False, "partial_state is_complete must be False")
    mark("partial state excludes unassigned blocks")

    default_weights_prob = make_equal_bay_prob(weights=None)
    default_weights_state = build_state(default_weights_prob, [make_assignment(1, 1, entry_time=0, exit_time=6)])
    default_weights_value = run_compute_value_with_immutability_check(
        default_weights_prob,
        default_weights_state,
        "default_weights",
    )
    assert_close(default_weights_value.w1, 1.0, "default_weights w1")
    assert_close(default_weights_value.w2, 1.0, "default_weights w2")
    assert_close(default_weights_value.w3, 1.0, "default_weights w3")
    mark("default weight fallback")

    weighted_prob = make_equal_bay_prob(weights={"w1": 2.0, "w2": 3.0, "w3": 5.0})
    weighted_state = build_state(
        weighted_prob,
        [
            make_assignment(0, 0, entry_time=0, exit_time=11),
            make_assignment(2, 1, entry_time=0, exit_time=8),
        ],
    )
    weighted_value = run_compute_value_with_immutability_check(weighted_prob, weighted_state, "weighted_objective")
    assert_close(weighted_value.obj1, 1.0, "weighted_objective obj1")
    assert_close(weighted_value.obj2, 2.0, "weighted_objective obj2")
    assert_close(weighted_value.obj3, 0.0, "weighted_objective obj3")
    assert_close(weighted_value.objective, 2.0 * 1.0 + 3.0 * 2.0 + 5.0 * 0.0, "weighted_objective total")
    mark("weighted full objective")

    insert_no_tardy_state = build_state(base_prob, [])
    insert_no_tardy_change = AssignmentChange(
        block_id=0,
        old_assignment=None,
        new_assignment=make_assignment(0, 0, entry_time=0, exit_time=5),
    )
    insert_no_tardy_delta = run_compute_delta_with_immutability_check(
        base_prob,
        insert_no_tardy_state,
        insert_no_tardy_change,
        "insert_no_tardy",
    )
    require(insert_no_tardy_delta.change_type == "INSERT", "insert_no_tardy change_type mismatch")
    assert_close(insert_no_tardy_delta.delta_obj1, 0.0, "insert_no_tardy delta_obj1")
    assert_close(insert_no_tardy_delta.delta_obj2, 4.0, "insert_no_tardy delta_obj2")
    assert_close(insert_no_tardy_delta.delta_obj3, 0.0, "insert_no_tardy delta_obj3")
    check_delta_matches_recomputation(base_prob, insert_no_tardy_state, insert_no_tardy_change, "insert_no_tardy")
    mark("insert without tardiness")

    insert_tardy_change = AssignmentChange(
        block_id=1,
        old_assignment=None,
        new_assignment=make_assignment(1, 1, entry_time=0, exit_time=7),
    )
    insert_tardy_delta = run_compute_delta_with_immutability_check(
        base_prob,
        build_state(base_prob, []),
        insert_tardy_change,
        "insert_tardy",
    )
    assert_close(insert_tardy_delta.old_tardiness, 0.0, "insert_tardy old_tardiness")
    assert_close(insert_tardy_delta.new_tardiness, 1.0, "insert_tardy new_tardiness")
    assert_close(insert_tardy_delta.delta_obj1, 1.0, "insert_tardy delta_obj1")
    assert_close(insert_tardy_delta.delta_obj2, 3.0, "insert_tardy delta_obj2")
    assert_close(insert_tardy_delta.delta_obj3, 0.0, "insert_tardy delta_obj3")
    check_delta_matches_recomputation(base_prob, build_state(base_prob, []), insert_tardy_change, "insert_tardy")
    mark("insert with tardiness")

    remove_state = build_state(base_prob, [make_assignment(0, 0, entry_time=0, exit_time=5)])
    remove_change = AssignmentChange(
        block_id=0,
        old_assignment=make_assignment(0, 0, entry_time=0, exit_time=5),
        new_assignment=None,
    )
    remove_delta = run_compute_delta_with_immutability_check(base_prob, remove_state, remove_change, "remove")
    require(remove_delta.change_type == "REMOVE", "remove change_type mismatch")
    assert_close(remove_delta.delta_obj2, -4.0, "remove delta_obj2")
    check_delta_matches_recomputation(base_prob, remove_state, remove_change, "remove")
    mark("remove assignment")

    replace_same_bay_state = build_state(base_prob, [make_assignment(0, 0, entry_time=0, exit_time=5)])
    replace_same_bay_change = AssignmentChange(
        block_id=0,
        old_assignment=make_assignment(0, 0, entry_time=0, exit_time=5),
        new_assignment=make_assignment(0, 0, entry_time=0, exit_time=11),
    )
    replace_same_bay_delta = run_compute_delta_with_immutability_check(
        base_prob,
        replace_same_bay_state,
        replace_same_bay_change,
        "replace_same_bay_exit_only",
    )
    require(replace_same_bay_delta.change_type == "REPLACE", "replace_same_bay change_type mismatch")
    assert_close(replace_same_bay_delta.delta_obj1, 1.0, "replace_same_bay delta_obj1")
    assert_close(replace_same_bay_delta.delta_obj2, 0.0, "replace_same_bay delta_obj2")
    assert_close(replace_same_bay_delta.delta_obj3, 0.0, "replace_same_bay delta_obj3")
    require(replace_same_bay_delta.affected_bay_ids == (0,), "replace_same_bay affected_bay_ids mismatch")
    check_delta_matches_recomputation(
        base_prob,
        replace_same_bay_state,
        replace_same_bay_change,
        "replace_same_bay_exit_only",
    )
    mark("replace in same bay with exit-time change")

    other_bay_state = build_state(
        base_prob,
        [
            make_assignment(0, 0, entry_time=0, exit_time=5),
            make_assignment(2, 1, entry_time=0, exit_time=8),
        ],
    )
    replace_other_bay_change = AssignmentChange(
        block_id=0,
        old_assignment=make_assignment(0, 0, entry_time=0, exit_time=5),
        new_assignment=make_assignment(0, 1, entry_time=0, exit_time=5),
    )
    replace_other_bay_delta = run_compute_delta_with_immutability_check(
        base_prob,
        other_bay_state,
        replace_other_bay_change,
        "replace_other_bay",
    )
    assert_close(replace_other_bay_delta.delta_obj1, 0.0, "replace_other_bay delta_obj1")
    assert_close(replace_other_bay_delta.delta_obj2, 4.0, "replace_other_bay delta_obj2")
    assert_close(replace_other_bay_delta.delta_obj3, 6.0, "replace_other_bay delta_obj3")
    require(replace_other_bay_delta.affected_bay_ids == (0, 1), "replace_other_bay affected_bay_ids mismatch")
    check_delta_matches_recomputation(base_prob, other_bay_state, replace_other_bay_change, "replace_other_bay")
    mark("replace to a different bay")

    position_only_state = build_state(base_prob, [make_assignment(0, 0, entry_time=0, exit_time=5)])
    position_only_change = AssignmentChange(
        block_id=0,
        old_assignment=make_assignment(0, 0, entry_time=0, exit_time=5, x=0, y=0, orient_idx=0),
        new_assignment=make_assignment(0, 0, entry_time=2, exit_time=5, x=3, y=4, orient_idx=1),
    )
    position_only_delta = run_compute_delta_with_immutability_check(
        base_prob,
        position_only_state,
        position_only_change,
        "position_orientation_entry_only",
    )
    assert_close(position_only_delta.delta_obj1, 0.0, "position_orientation_entry_only delta_obj1")
    assert_close(position_only_delta.delta_obj2, 0.0, "position_orientation_entry_only delta_obj2")
    assert_close(position_only_delta.delta_obj3, 0.0, "position_orientation_entry_only delta_obj3")
    assert_close(position_only_delta.delta_objective, 0.0, "position_orientation_entry_only delta_objective")
    check_delta_matches_recomputation(
        base_prob,
        position_only_state,
        position_only_change,
        "position_orientation_entry_only",
    )
    mark("position, orientation, and entry-only replace")

    due_date_state = build_state(base_prob, [make_assignment(1, 0, entry_time=0, exit_time=6)])
    due_date_value = run_compute_value_with_immutability_check(base_prob, due_date_state, "due_date_boundary")
    assert_close(due_date_value.obj1, 0.0, "due_date_boundary obj1 at due date")
    due_date_change = AssignmentChange(
        block_id=1,
        old_assignment=make_assignment(1, 0, entry_time=0, exit_time=6),
        new_assignment=make_assignment(1, 0, entry_time=0, exit_time=7),
    )
    due_date_delta = run_compute_delta_with_immutability_check(
        base_prob,
        due_date_state,
        due_date_change,
        "due_date_boundary",
    )
    assert_close(due_date_delta.delta_obj1, 1.0, "due_date_boundary delta_obj1")
    check_delta_matches_recomputation(base_prob, due_date_state, due_date_change, "due_date_boundary")
    mark("due-date boundary")

    floor_prob = make_floor_boundary_prob()
    floor_state = build_state(floor_prob, [make_assignment(0, 0, entry_time=0, exit_time=5)])
    floor_value = run_compute_value_with_immutability_check(floor_prob, floor_state, "floor_boundary_before")
    assert_close(floor_value.obj2, 4.0, "floor_boundary_before obj2")
    floor_change = AssignmentChange(
        block_id=1,
        old_assignment=None,
        new_assignment=make_assignment(1, 0, entry_time=0, exit_time=5),
    )
    floor_delta = run_compute_delta_with_immutability_check(floor_prob, floor_state, floor_change, "floor_boundary")
    assert_close(floor_delta.before_obj2, 4.0, "floor_boundary before_obj2")
    assert_close(floor_delta.after_obj2, 5.0, "floor_boundary after_obj2")
    assert_close(floor_delta.delta_obj2, 1.0, "floor_boundary delta_obj2")
    check_delta_matches_recomputation(floor_prob, floor_state, floor_change, "floor_boundary")
    mark("math.floor boundary")

    single_bay_prob = make_single_bay_prob()
    single_bay_state = build_state(single_bay_prob, [make_assignment(0, 0, entry_time=0, exit_time=4)])
    single_bay_value = run_compute_value_with_immutability_check(single_bay_prob, single_bay_state, "single_bay")
    assert_close(single_bay_value.obj2, 0.0, "single_bay obj2")
    mark("single bay obj2 zero")

    return {
        "executed_tests": tuple(executed),
        "test_count": len(executed),
    }


def build_prob1_partial_state(
    prob_info: dict,
    max_blocks: int,
    max_candidates: int,
) -> SolutionState:
    """Build a deterministic feasible partial state using the current engine helpers."""
    state = SolutionState(prob_info)
    requested_blocks = min(max_blocks, len(prob_info["blocks"]))

    for block_id in range(requested_blocks):
        candidates = generate_candidate_placements(
            prob_info=prob_info,
            block_id=block_id,
            partial_assignments=state,
            config={"max_candidate_positions": None},
        )
        selected_candidate = None
        for candidate in candidates[:max_candidates]:
            final_result = evaluate_final_candidate_feasibility(prob_info, state, candidate)
            if final_result.feasible:
                selected_candidate = candidate
                break
        if selected_candidate is None:
            raise AssertionError(
                f"Failed to build prob_1 partial state: no feasible candidate found for block_id {block_id}."
            )
        state.add_assignment(selected_candidate)

    state.validate_internal_state()
    return state


def make_prob1_changes(prob_info: dict, state: SolutionState) -> dict[str, AssignmentChange]:
    """Create representative INSERT, REMOVE, and REPLACE changes on the prob_1 partial state."""
    placed_block_ids = sorted(state.assignments)
    require(placed_block_ids, "prob_1 partial state must contain at least one assignment.")
    require(len(prob_info["bays"]) >= 2, "prob_1 verification expects at least two bays.")

    insert_block_id = max(placed_block_ids) + 1
    require(insert_block_id < len(prob_info["blocks"]), "prob_1 partial state needs at least one unassigned block.")
    insert_candidates = generate_candidate_placements(
        prob_info=prob_info,
        block_id=insert_block_id,
        partial_assignments=state,
        config={"max_candidate_positions": None},
    )
    require(insert_candidates, f"No candidates generated for prob_1 insert block {insert_block_id}.")
    insert_change = AssignmentChange(
        block_id=insert_block_id,
        old_assignment=None,
        new_assignment=insert_candidates[0],
    )

    exit_block_id = placed_block_ids[0]
    exit_old = state.get_assignment(exit_block_id)
    require(exit_old is not None, "Missing assignment for prob_1 exit-time replace.")
    exit_replace_change = AssignmentChange(
        block_id=exit_block_id,
        old_assignment=exit_old,
        new_assignment=replace(exit_old, exit_time=exit_old.exit_time + 1),
    )

    bay_move_block_id = placed_block_ids[1] if len(placed_block_ids) >= 2 else placed_block_ids[0]
    bay_move_old = state.get_assignment(bay_move_block_id)
    require(bay_move_old is not None, "Missing assignment for prob_1 bay replace.")
    other_bay_id = (bay_move_old.bay_id + 1) % len(prob_info["bays"])
    bay_replace_change = AssignmentChange(
        block_id=bay_move_block_id,
        old_assignment=bay_move_old,
        new_assignment=replace(bay_move_old, bay_id=other_bay_id),
    )

    remove_block_id = placed_block_ids[-1]
    remove_old = state.get_assignment(remove_block_id)
    require(remove_old is not None, "Missing assignment for prob_1 remove.")
    remove_change = AssignmentChange(
        block_id=remove_block_id,
        old_assignment=remove_old,
        new_assignment=None,
    )

    position_block_id = placed_block_ids[-2] if len(placed_block_ids) >= 2 else placed_block_ids[0]
    position_old = state.get_assignment(position_block_id)
    require(position_old is not None, "Missing assignment for prob_1 position replace.")
    position_change = AssignmentChange(
        block_id=position_block_id,
        old_assignment=position_old,
        new_assignment=replace(
            position_old,
            x=position_old.x + 1,
            orient_idx=position_old.orient_idx,
            entry_time=position_old.entry_time,
        ),
    )

    return {
        "insert": insert_change,
        "replace_exit_time": exit_replace_change,
        "replace_other_bay": bay_replace_change,
        "remove": remove_change,
        "replace_position_only": position_change,
    }


def measure_prob1_performance(
    prob_info: dict,
    state: SolutionState,
    change: AssignmentChange,
    repeat_count: int,
) -> dict[str, float]:
    """Measure rough elapsed times for full recomputation and fast delta."""
    before_snapshot = make_state_snapshot(state)

    value_start = time.perf_counter()
    for _ in range(repeat_count):
        compute_objective_value(prob_info, state)
    value_time = time.perf_counter() - value_start

    delta_start = time.perf_counter()
    for _ in range(repeat_count):
        compute_objective_delta(prob_info, state, change)
    delta_time = time.perf_counter() - delta_start

    assert_state_unchanged(before_snapshot, state, "prob_1 performance measurement")
    return {
        "value_time_seconds": value_time,
        "delta_time_seconds": delta_time,
        "repeat_count": repeat_count,
    }


def run_prob1_checks(problem_path: Path, max_blocks: int, max_candidates: int, perf_repeat: int, verbose: bool) -> dict:
    """Run the requested prob_1-style verification on a deterministic partial state."""
    prob_info = load_problem(problem_path)
    state = build_prob1_partial_state(prob_info, max_blocks=max_blocks, max_candidates=max_candidates)
    state_value = run_compute_value_with_immutability_check(prob_info, state, "prob_1 partial state")

    changes = make_prob1_changes(prob_info, state)
    delta_results: dict[str, dict[str, float]] = {}
    for name, change in changes.items():
        delta_results[name] = check_delta_matches_recomputation(prob_info, state, change, f"prob_1 {name}")
        if verbose:
            print(f"[prob_1] PASS - {name}")

    position_delta = run_compute_delta_with_immutability_check(
        prob_info,
        state,
        changes["replace_position_only"],
        "prob_1 position_only_zero",
    )
    assert_close(position_delta.delta_objective, 0.0, "prob_1 position_only_zero delta_objective")

    performance = measure_prob1_performance(
        prob_info=prob_info,
        state=state,
        change=changes["replace_exit_time"],
        repeat_count=perf_repeat,
    )

    return {
        "problem_path": str(problem_path),
        "assigned_block_count": state_value.assigned_block_count,
        "objective": state_value.objective,
        "delta_results": delta_results,
        "performance": performance,
    }


def print_summary(synthetic_summary: dict, prob1_summary: dict) -> None:
    """Print a compact success summary."""
    print("Objective check")
    print("=" * 50)
    print(f"synthetic tests passed:      {synthetic_summary['test_count']}")
    print(f"prob_1 partial blocks:       {prob1_summary['assigned_block_count']}")
    print(f"prob_1 objective:            {prob1_summary['objective']:.6f}")
    print(f"timing repeats:              {prob1_summary['performance']['repeat_count']}")
    print(f"value time:                  {prob1_summary['performance']['value_time_seconds']:.6f}s")
    print(f"delta time:                  {prob1_summary['performance']['delta_time_seconds']:.6f}s")


def main() -> None:
    """Run all synthetic and prob_1 objective checks."""
    args = parse_args()
    problem_path = Path(args.problem).expanduser().resolve()

    synthetic_summary = run_synthetic_tests(verbose=args.verbose)
    prob1_summary = run_prob1_checks(
        problem_path=problem_path,
        max_blocks=args.prob_blocks,
        max_candidates=args.max_candidates,
        perf_repeat=args.perf_repeat,
        verbose=args.verbose,
    )
    print_summary(synthetic_summary, prob1_summary)


if __name__ == "__main__":
    main()
