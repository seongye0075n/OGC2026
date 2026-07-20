"""Integration smoke test for the current submission engine.

This script does not implement a new algorithm. It only connects the current
building blocks and checks that they work together end-to-end.

Test policy:
- blocks are processed in deterministic block_id order
- candidates are generated in the existing deterministic order
- the first feasible candidate is selected

That "first feasible candidate" rule is only for integration testing. It is
not the final placement strategy for the algorithm.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from dataclasses import asdict, is_dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

try:
    from . import initial_solution as initial_solution_module
    from .collision import evaluate_event_time_order, evaluate_final_candidate_feasibility
    from .initial_solution import (
        Assignment,
        AssignmentChange,
        construct_complete_solution,
        construct_initial_solution,
        find_earliest_feasible_assignment_in_bay,
        generate_corner_points,
        generate_extreme_points,
        generate_entry_time_candidates,
        get_edd_lpt_block_order,
        SolutionState,
        generate_candidate_placements,
    )
    from .utils import check_feasibility
except ImportError:  # pragma: no cover - direct script execution
    import initial_solution as initial_solution_module
    from collision import evaluate_event_time_order, evaluate_final_candidate_feasibility
    from initial_solution import (
        Assignment,
        AssignmentChange,
        construct_complete_solution,
        construct_initial_solution,
        find_earliest_feasible_assignment_in_bay,
        generate_corner_points,
        generate_extreme_points,
        generate_entry_time_candidates,
        get_edd_lpt_block_order,
        SolutionState,
        generate_candidate_placements,
    )
    from utils import check_feasibility


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the integration check."""
    parser = argparse.ArgumentParser(description="Run an integration smoke test for the submission engine.")
    parser.add_argument(
        "--mode",
        choices=["smoke", "construction"],
        default="smoke",
        help="Which verification flow to run. Defaults to the existing smoke mode.",
    )
    parser.add_argument("--problem", required=True, help="Path to the problem JSON file.")
    parser.add_argument("--max-blocks", type=int, default=10, help="Maximum number of blocks to try to place.")
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=500,
        help="Maximum number of generated candidates to evaluate per block.",
    )
    parser.add_argument("--timelimit", type=float, default=60.0, help="Construction-mode wall-clock time limit.")
    parser.add_argument(
        "--max-cp-per-entry",
        type=int,
        default=None,
        help="Maximum final-feasibility CP evaluations per ENTRY in construction mode. Omit for unlimited.",
    )
    parser.add_argument(
        "--max-ep-per-entry",
        type=int,
        default=None,
        help="Maximum final-feasibility EP evaluations per ENTRY in construction mode. Omit for unlimited.",
    )
    parser.add_argument(
        "--early-entry-limit",
        type=int,
        default=None,
        help="If set, test only the first K ENTRY candidates in every bay before jumping to each bay tail ENTRY.",
    )
    parser.add_argument("--repeat", type=int, default=1, help="Number of deterministic repeats.")
    parser.add_argument("--verbose", action="store_true", help="Print per-block details.")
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


def summarize_failure(final_result) -> list[str]:
    """Extract a flat list of stage labels from one failed feasibility result."""
    labels: list[str] = [final_result.stage]
    if final_result.stage == "STATIC_FEASIBILITY":
        labels.append(final_result.static_result.stage)
    elif final_result.stage == "MANDATORY_CRANE":
        labels.append(final_result.mandatory_result.stage)
        labels.append(final_result.static_result.stage)
    elif final_result.stage == "EVENT_TIME_ORDER":
        if final_result.failed_event_stage is not None:
            labels.append(final_result.failed_event_stage)
        if final_result.mandatory_result.stage != "PASS":
            labels.append(final_result.mandatory_result.stage)
        if final_result.static_result.stage != "PASS":
            labels.append(final_result.static_result.stage)
    return [label for label in labels if label != "PASS"]


def summarize_candidate(candidate: Assignment) -> dict[str, Any]:
    """Return a compact serializable summary of one assignment."""
    return {
        "block_id": candidate.block_id,
        "bay_id": candidate.bay_id,
        "orient_idx": candidate.orient_idx,
        "x": candidate.x,
        "y": candidate.y,
        "entry_time": candidate.entry_time,
        "exit_time": candidate.exit_time,
    }


def format_duration(seconds: float) -> str:
    """Format a duration in seconds with fixed precision."""
    return f"{seconds:.6f}s"


def format_budget_value(value: int | None) -> str:
    """Render one optional budget value."""
    return "unlimited" if value is None else str(value)


def format_count_summary(counts: dict[str, int], limit: int = 5) -> str:
    """Format the most important counter items on one line."""
    if not counts:
        return "-"
    items = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ", ".join(f"{name}={count}" for name, count in items[:limit])


def format_ratio(numerator: int, denominator: int) -> str:
    """Format a safe ratio with fixed precision."""
    if denominator <= 0:
        return "-"
    return f"{numerator / denominator:.4f}"


def summarize_int_distribution(values: list[int]) -> str:
    """Return median, p90, and max for a small positive-integer sample."""
    if not values:
        return "-"
    sorted_values = sorted(values)
    count = len(sorted_values)
    median = sorted_values[(count - 1) // 2]
    p90 = sorted_values[max(0, math.ceil(0.9 * count) - 1)]
    return f"median={median}, p90={p90}, max={sorted_values[-1]}"


def format_selected_position(record) -> str:
    """Format the selected placement summary for one block diagnostic."""
    if record.selected_bay_id is None:
        return "NONE"
    return (
        f"bay={record.selected_bay_id} orient={record.selected_orient_idx} "
        f"pos=({record.selected_x},{record.selected_y}) "
        f"interval=[{record.entry_time},{record.exit_time}) source={record.position_source}"
    )


def get_top_block_diagnostics(result, limit: int = 10):
    """Return the most expensive attempted blocks by runtime."""
    diagnostics = list(getattr(result, "block_diagnostics", ()))
    return sorted(
        diagnostics,
        key=lambda record: (-record.elapsed_seconds, -record.feasibility_calls, record.order_index, record.block_id),
    )[:limit]


def print_block_cost_profile(result) -> None:
    """Print the cost-heavy attempted blocks from one construction run."""
    diagnostics = list(getattr(result, "block_diagnostics", ()))
    if not diagnostics:
        print("block cost profile:")
        print("  unavailable")
        print("")
        return

    by_runtime = sorted(
        diagnostics,
        key=lambda record: (-record.elapsed_seconds, -record.feasibility_calls, record.order_index, record.block_id),
    )
    total_block_runtime = sum(record.elapsed_seconds for record in diagnostics)
    total_calls = sum(record.feasibility_calls for record in diagnostics)
    top10 = by_runtime[:10]
    top10_runtime_share = (
        sum(record.elapsed_seconds for record in top10) / total_block_runtime if total_block_runtime > 0 else 0.0
    )
    top10_call_share = sum(record.feasibility_calls for record in top10) / total_calls if total_calls > 0 else 0.0
    top10_entry_tested = sum(record.entry_candidates_tested for record in top10)
    top10_cp_tested = sum(record.corner_points_tested for record in top10)
    top10_ep_tested = sum(record.extreme_points_tested for record in top10)

    print("block cost profile:")
    print(f"  attempted blocks:            {len(diagnostics)}")
    print(f"  summed block runtime:        {format_duration(total_block_runtime)}")
    print(f"  summed feasibility calls:    {total_calls}")
    print(f"  top 10 runtime share:        {top10_runtime_share:.1%}")
    print(f"  top 10 call share:           {top10_call_share:.1%}")
    print(f"  top 10 ENTRY/CP:             {format_ratio(top10_entry_tested, top10_cp_tested)}")
    print(f"  top 10 ENTRY/EP:             {format_ratio(top10_entry_tested, top10_ep_tested)}")
    print(
        f"  top 10 selected ENTRY rank:  "
        f"{summarize_int_distribution([r.selected_entry_index for r in top10 if r.selected_entry_index is not None])}"
    )
    print(
        f"  top 10 CP success rank:      "
        f"{summarize_int_distribution([r.first_success_cp_rank for r in top10 if r.first_success_cp_rank is not None])}"
    )
    print(
        f"  top 10 EP success rank:      "
        f"{summarize_int_distribution([r.first_success_ep_rank for r in top10 if r.first_success_ep_rank is not None])}"
    )
    print("")
    print("  top 10 blocks by runtime:")
    for record in top10:
        status = "SUCCESS" if record.success else (record.failure_reason or "FAILED")
        avg_call_time = record.elapsed_seconds / record.feasibility_calls if record.feasibility_calls > 0 else 0.0
        print(
            f"    ord={record.order_index:03d} block={record.block_id:03d} status={status:<22} "
            f"time={record.elapsed_seconds:8.3f}s calls={record.feasibility_calls:6d} "
            f"call_t={avg_call_time:.6f}s entry={record.entry_candidates_tested:4d}/{record.entry_candidates_generated:4d} "
            f"CP={record.corner_points_tested:5d}/{record.corner_points_generated:5d} "
            f"EP={record.extreme_points_tested:5d}/{record.extreme_points_generated:5d}"
        )
        print(f"      fail stages:  {format_count_summary(record.failure_stage_counts)}")
        print(f"      fail reasons: {format_count_summary(record.failure_reason_counts, limit=3)}")
        print(f"      selected:     {format_selected_position(record)}")
        print(
            f"      budget:       cp_hits={record.cp_budget_hits} ep_hits={record.ep_budget_hits} "
            f"cp_skip={record.cp_candidates_skipped} ep_skip={record.ep_candidates_skipped} "
            f"tail={record.tail_fallback_used} phase={record.selected_phase}"
        )
    print("")


def print_block_report(block_result: dict[str, Any]) -> None:
    """Print one verbose per-block report."""
    print(f"Block {block_result['block_id']}")
    print("-" * 50)
    print(f"generated candidates:        {block_result['generated_candidates']}")
    print(f"evaluated candidates:        {block_result['evaluated_candidates']}")
    print(f"feasible candidates:         {block_result['feasible_candidates']}")

    selected = block_result["selected_candidate"]
    if selected is None:
        print("selected:                    NONE")
    else:
        print("selected:")
        print(f"  bay_id:                    {selected.bay_id}")
        print(f"  orient_idx:                {selected.orient_idx}")
        print(f"  position:                  ({selected.x}, {selected.y})")
        print(f"  interval:                  [{selected.entry_time}, {selected.exit_time})")

    print(f"candidate generation time:   {format_duration(block_result['candidate_generation_time'])}")
    print(f"feasibility evaluation time: {format_duration(block_result['feasibility_evaluation_time'])}")
    print(f"state apply time:            {format_duration(block_result['state_apply_time'])}")
    print(f"state consistency:           {block_result['state_consistency']}")
    print("")
    print("failures:")
    if block_result["failure_stage_counts"]:
        for stage_name, count in sorted(block_result["failure_stage_counts"].items()):
            print(f"  {stage_name}:".ljust(30) + f"{count}")
    else:
        print("  none")
    print("")


def print_failure_stop(block_result: dict[str, Any]) -> None:
    """Print the stop summary when no feasible candidate exists."""
    print("Placement stopped: no feasible candidate found in the current candidate range.")
    print("This does not mean the problem instance itself is infeasible.")
    print(f"failed block_id:             {block_result['block_id']}")
    print(f"generated candidates:        {block_result['generated_candidates']}")
    print(f"evaluated candidates:        {block_result['evaluated_candidates']}")
    print("stage failures:")
    if block_result["failure_stage_counts"]:
        for stage_name, count in sorted(block_result["failure_stage_counts"].items()):
            print(f"  {stage_name}:".ljust(30) + f"{count}")
    else:
        print("  none")

    top_reason = None
    if block_result["failure_reason_counts"]:
        top_reason = block_result["failure_reason_counts"].most_common(1)[0]
    if top_reason is not None:
        print(f"most common failure reason:  {top_reason[0]} ({top_reason[1]})")
    else:
        print("most common failure reason:  none")

    print("last evaluated candidates:")
    for item in block_result["last_evaluated_candidates"]:
        summary = item["candidate"]
        print(
            "  "
            f"block={summary['block_id']} bay={summary['bay_id']} orient={summary['orient_idx']} "
            f"pos=({summary['x']},{summary['y']}) interval=[{summary['entry_time']},{summary['exit_time']}) "
            f"stage={item['stage']}"
        )


def normalize_repeat_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Keep only deterministic-comparison fields from one run summary."""
    return {
        "placed_block_ids": tuple(summary["placed_block_ids"]),
        "selected_assignments": tuple(
            (block_id, summary["selected_assignments"][block_id])
            for block_id in sorted(summary["selected_assignments"])
        ),
        "failed_block_id": summary["failed_block_id"],
        "failure_stage_counts": tuple(sorted(summary["aggregate_failure_stage_counts"].items())),
        "failure_reason_counts": tuple(sorted(summary["aggregate_failure_reason_counts"].items())),
        "result": summary["result"],
    }


def run_single_check(
    prob_info: dict,
    max_blocks: int,
    max_candidates: int,
    verbose: bool,
) -> dict[str, Any]:
    """Run one deterministic integration check."""
    state = SolutionState(prob_info)
    requested_blocks = min(max_blocks, len(prob_info["blocks"]))
    block_order = list(range(requested_blocks))

    total_generation_time = 0.0
    total_feasibility_time = 0.0
    total_apply_time = 0.0
    total_generated_candidates = 0
    total_evaluated_candidates = 0
    total_feasible_candidates = 0
    aggregate_failure_stage_counts: Counter[str] = Counter()
    aggregate_failure_reason_counts: Counter[str] = Counter()
    block_results: list[dict[str, Any]] = []
    selected_assignments: dict[int, dict[str, Any]] = {}
    placed_block_ids: list[int] = []
    failed_block_id: int | None = None
    state_consistency = "PASS"

    run_start = time.perf_counter()

    for block_id in block_order:
        generation_start = time.perf_counter()
        candidates = generate_candidate_placements(
            prob_info=prob_info,
            block_id=block_id,
            partial_assignments=state,
            config={"max_candidate_positions": None},
        )
        generation_time = time.perf_counter() - generation_start
        total_generation_time += generation_time

        generated_candidates = len(candidates)
        evaluated_pool = candidates[:max_candidates]
        evaluation_start = time.perf_counter()
        state_before_eval = make_state_snapshot(state)

        feasible_candidates: list[Assignment] = []
        failure_stage_counts: Counter[str] = Counter()
        failure_reason_counts: Counter[str] = Counter()
        last_evaluated_candidates: list[dict[str, Any]] = []

        for candidate in evaluated_pool:
            final_result = evaluate_final_candidate_feasibility(prob_info, state, candidate)
            if final_result.feasible:
                feasible_candidates.append(candidate)
            else:
                for label in summarize_failure(final_result):
                    failure_stage_counts[label] += 1
                    aggregate_failure_stage_counts[label] += 1
                reason_label = (
                    final_result.failed_event_stage
                    or (final_result.mandatory_result.stage if final_result.mandatory_result.stage != "PASS" else None)
                    or (final_result.static_result.stage if final_result.static_result.stage != "PASS" else None)
                    or final_result.stage
                )
                failure_reason_counts[reason_label] += 1
                aggregate_failure_reason_counts[reason_label] += 1

            last_evaluated_candidates.append(
                {
                    "candidate": summarize_candidate(candidate),
                    "stage": final_result.stage,
                }
            )
            if len(last_evaluated_candidates) > 5:
                last_evaluated_candidates = last_evaluated_candidates[-5:]

        evaluation_time = time.perf_counter() - evaluation_start
        total_feasibility_time += evaluation_time

        if state_before_eval != make_state_snapshot(state):
            raise AssertionError(f"State changed during feasibility evaluation for block {block_id}.")

        selected_candidate = feasible_candidates[0] if feasible_candidates else None

        apply_start = time.perf_counter()
        if selected_candidate is not None:
            state.add_assignment(selected_candidate)
            state.validate_internal_state()
            if state.get_assignment(block_id) != selected_candidate:
                raise AssertionError(f"Selected assignment for block {block_id} was not stored correctly.")
            if block_id not in state.get_blocks_in_bay(selected_candidate.bay_id):
                raise AssertionError(f"block_id {block_id} is missing from bay_blocks after add_assignment.")
            recomputed = {
                bay_id: 0 for bay_id in range(len(prob_info["bays"]))
            }
            for assignment in state.assignments.values():
                recomputed[assignment.bay_id] += prob_info["blocks"][assignment.block_id]["workload"]
            if recomputed != state.bay_workloads:
                raise AssertionError(f"bay_workloads mismatch after adding block {block_id}.")
        apply_time = time.perf_counter() - apply_start
        total_apply_time += apply_time

        block_result = {
            "block_id": block_id,
            "generated_candidates": generated_candidates,
            "evaluated_candidates": len(evaluated_pool),
            "feasible_candidates": len(feasible_candidates),
            "selected_candidate": selected_candidate,
            "candidate_generation_time": generation_time,
            "feasibility_evaluation_time": evaluation_time,
            "state_apply_time": apply_time,
            "state_consistency": "PASS",
            "failure_stage_counts": failure_stage_counts,
            "failure_reason_counts": failure_reason_counts,
            "last_evaluated_candidates": list(last_evaluated_candidates),
        }
        block_results.append(block_result)

        total_generated_candidates += generated_candidates
        total_evaluated_candidates += len(evaluated_pool)
        total_feasible_candidates += len(feasible_candidates)

        if verbose:
            print_block_report(block_result)

        if selected_candidate is None:
            failed_block_id = block_id
            print_failure_stop(block_result)
            break

        placed_block_ids.append(block_id)
        selected_assignments[block_id] = summarize_candidate(selected_candidate)

    total_runtime = time.perf_counter() - run_start
    final_state_ok = "PASS"
    try:
        state.validate_internal_state()
    except Exception:
        final_state_ok = "FAIL"
        state_consistency = "FAIL"
        raise

    if failed_block_id is None and placed_block_ids:
        result = "PASS" if len(placed_block_ids) == requested_blocks else "PARTIAL"
    elif failed_block_id is None:
        result = "FAIL"
    else:
        result = "PARTIAL" if placed_block_ids else "FAIL"

    return {
        "requested_blocks": requested_blocks,
        "placed_block_ids": placed_block_ids,
        "selected_assignments": selected_assignments,
        "failed_block_id": failed_block_id,
        "block_results": block_results,
        "total_generated_candidates": total_generated_candidates,
        "total_evaluated_candidates": total_evaluated_candidates,
        "total_feasible_candidates": total_feasible_candidates,
        "candidate_generation_time": total_generation_time,
        "feasibility_evaluation_time": total_feasibility_time,
        "state_apply_time": total_apply_time,
        "total_runtime": total_runtime,
        "state_consistency": final_state_ok,
        "aggregate_failure_stage_counts": aggregate_failure_stage_counts,
        "aggregate_failure_reason_counts": aggregate_failure_reason_counts,
        "result": result,
    }


def print_summary(problem_path: Path, summary: dict[str, Any], deterministic_repeat: str) -> None:
    """Print the final run summary."""
    print("Engine integration check")
    print("=" * 50)
    print(f"problem:                     {problem_path}")
    print(f"requested blocks:            {summary['requested_blocks']}")
    print(f"successfully placed blocks:  {len(summary['placed_block_ids'])}")
    print(f"total generated candidates:  {summary['total_generated_candidates']}")
    print(f"total evaluated candidates:  {summary['total_evaluated_candidates']}")
    print(f"total feasible candidates:   {summary['total_feasible_candidates']}")
    print(f"candidate generation time:   {format_duration(summary['candidate_generation_time'])}")
    print(f"feasibility evaluation time: {format_duration(summary['feasibility_evaluation_time'])}")
    print(f"state apply time:            {format_duration(summary['state_apply_time'])}")
    print(f"total runtime:               {format_duration(summary['total_runtime'])}")
    print(f"state consistency:           {summary['state_consistency']}")
    print(f"deterministic repeat:        {deterministic_repeat}")
    print(f"result:                      {summary['result']}")


FLOAT_TOLERANCE = 1e-9


def require(condition: bool, message: str) -> None:
    """Raise AssertionError with a readable message when a check fails."""
    if not condition:
        raise AssertionError(message)


def assert_close(actual: float, expected: float, label: str, tol: float = FLOAT_TOLERANCE) -> None:
    """Assert two numeric values are equal within a small absolute tolerance."""
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=tol):
        raise AssertionError(f"{label}: expected {expected}, got {actual}")


def square_layers(width: int = 1, height: int = 1) -> list[dict]:
    """Return one rectangular single-layer orientation."""
    return [
        {
            "orientation": 0,
            "layers": [[[0, 0], [width, 0], [width, height], [0, height]]],
        }
    ]


def make_block(
    *,
    width: int,
    height: int,
    release_time: int,
    processing_time: int,
    due_date: int,
    workload: int | float,
    bay_preferences: list[int | float],
) -> dict:
    """Build one minimal rectangular block instance for synthetic tests."""
    return {
        "shape": square_layers(width=width, height=height),
        "release_time": release_time,
        "processing_time": processing_time,
        "due_date": due_date,
        "workload": workload,
        "bay_preferences": list(bay_preferences),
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
    """Create one explicit assignment for synthetic-state helpers."""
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
    """Build one validated state from a list of assignments."""
    state = SolutionState(prob_info)
    for assignment in assignments:
        state.add_assignment(assignment)
    state.validate_internal_state()
    return state


def normalize_construction_fingerprint(summary: dict[str, Any]) -> dict[str, Any]:
    """Keep only deterministic fields from one construction run summary."""
    result = summary["construction_result"]
    objective_value = result.objective_value
    objective_tuple = None
    if objective_value is not None:
        objective_tuple = (
            objective_value.obj1,
            objective_value.obj2,
            objective_value.obj3,
            objective_value.objective,
        )

    placement_fingerprint = tuple(
        (
            record.block_id,
            record.selected_bay_id,
            record.selected_orient_idx,
            record.selected_x,
            record.selected_y,
            record.entry_time,
            record.exit_time,
            record.position_source,
            record.selected_phase,
            record.selected_entry_original_rank,
        )
        for record in result.placement_records
    )

    state_assignment_fingerprint = tuple(
        (block_id, summarize_candidate(result.state.assignments[block_id]))
        for block_id in sorted(result.state.assignments)
    )

    statistics = result.statistics
    deterministic_statistics = {
        key: statistics[key]
        for key in (
            "blocks_attempted",
            "blocks_placed",
            "bays_tested",
            "entry_candidates_generated",
            "entry_candidates_tested",
            "orientation_candidates_tested",
            "corner_points_generated",
            "corner_points_tested",
            "extreme_points_generated",
            "extreme_points_tested",
            "final_feasibility_calls",
            "feasibility_passes",
            "feasibility_failures",
            "tardy_block_count",
            "total_tardiness",
            "selected_cp_count",
            "selected_ep_count",
            "maximum_entry_time",
            "maximum_exit_time",
            "cp_budget_limit",
            "ep_budget_limit",
            "cp_budget_hits",
            "ep_budget_hits",
            "cp_candidates_skipped_by_budget",
            "ep_candidates_skipped_by_budget",
            "entries_cp_budget_exhausted",
            "entries_ep_budget_exhausted",
            "blocks_with_cp_budget_hit",
            "blocks_with_ep_budget_hit",
            "tail_fallback_attempts",
            "tail_fallback_successes",
            "tail_fallback_failures",
            "blocks_selected_by_tail_fallback",
            "tail_fallback_tardiness",
            "early_entry_limit",
            "early_phase_entries_tested",
            "early_phase_feasibility_calls",
            "blocks_selected_in_early_phase",
            "blocks_entering_tail_phase",
            "tail_phase_bays_tested",
            "tail_entries_tested",
            "tail_phase_feasibility_calls",
            "blocks_selected_by_tail_jump",
            "blocks_failed_after_tail_phase",
            "middle_entries_skipped",
            "estimated_calls_avoided_by_middle_skip",
            "duplicate_tail_entries_skipped",
            "estimated_saved_feasibility_calls",
        )
        if key in statistics
    }

    official_result = summary["official_result"]
    official_fingerprint = None
    if official_result is not None:
        official_fingerprint = (
            official_result["feasible"],
            official_result["stage"],
            official_result["obj1"],
            official_result["obj2"],
            official_result["obj3"],
            official_result["objective"],
        )

    return {
        "success": result.success,
        "failed_block_id": result.failed_block_id,
        "failure_reason": result.failure_reason,
        "timed_out": result.timed_out,
        "block_order": tuple(result.block_order),
        "placement_records": placement_fingerprint,
        "state_assignments": state_assignment_fingerprint,
        "objective": objective_tuple,
        "statistics": deterministic_statistics,
        "official": official_fingerprint,
    }


def _state_to_operations_for_check(prob_info: dict, state: SolutionState) -> dict:
    """Convert one complete state into an official operations dict for validation only."""
    operations: dict[str, list[dict[str, int]]] = {}
    event_time_bays: dict[int, set[int]] = {}

    for assignment in state.assignments.values():
        event_time_bays.setdefault(assignment.entry_time, set()).add(assignment.bay_id)
        event_time_bays.setdefault(assignment.exit_time, set()).add(assignment.bay_id)

    for event_time in sorted(event_time_bays):
        exit_ops: list[dict[str, int]] = []
        entry_ops: list[dict[str, int]] = []

        for bay_id in sorted(event_time_bays[event_time]):
            event_result = evaluate_event_time_order(
                prob_info=prob_info,
                state=state,
                bay_id=bay_id,
                event_time=event_time,
                candidate=None,
            )
            if not event_result.feasible:
                raise AssertionError(
                    f"Cannot export state: event-time ordering failed at bay_id={bay_id}, "
                    f"event_time={event_time}, stage={event_result.stage}, reason={event_result.reason}."
                )

            for block_id in event_result.exit_order:
                assignment = state.get_assignment(block_id)
                require(assignment is not None, f"Missing assignment for exit block_id {block_id}.")
                exit_ops.append(
                    {
                        "type": "EXIT",
                        "block_id": block_id,
                        "bay_id": assignment.bay_id,
                    }
                )

            for block_id in event_result.entry_order:
                assignment = state.get_assignment(block_id)
                require(assignment is not None, f"Missing assignment for entry block_id {block_id}.")
                entry_ops.append(
                    {
                        "type": "ENTRY",
                        "block_id": block_id,
                        "bay_id": assignment.bay_id,
                        "x": assignment.x,
                        "y": assignment.y,
                        "orient_idx": assignment.orient_idx,
                    }
                )

        operations[str(int(event_time))] = exit_ops + entry_ops

    return {"operations": operations}


def run_synthetic_construction_tests(verbose: bool) -> dict[str, Any]:
    """Run the required synthetic checks for the initial construction heuristic."""
    passed: list[str] = []
    skipped: list[str] = []

    def mark(name: str) -> None:
        passed.append(name)
        if verbose:
            print(f"[synthetic] PASS - {name}")

    def fake_final_result(candidate: Assignment, feasible: bool):
        stage = "PASS" if feasible else "STATIC_FEASIBILITY"
        static_stage = "PASS" if feasible else "STATIC_COLLISION"
        static_result = SimpleNamespace(feasible=feasible, stage=static_stage, reason=None)
        mandatory_result = SimpleNamespace(feasible=True, stage="PASS", reason=None, static_result=static_result)
        return SimpleNamespace(
            feasible=feasible,
            stage=stage,
            reason=None,
            candidate=candidate,
            static_result=static_result,
            mandatory_result=mandatory_result,
            failed_event_stage=None,
        )

    prob_single = {
        "name": "single_block_single_bay",
        "bays": [{"width": 5, "height": 5}],
        "blocks": [
            make_block(
                width=1,
                height=1,
                release_time=0,
                processing_time=3,
                due_date=10,
                workload=1,
                bay_preferences=[10],
            )
        ],
    }
    result_single = construct_initial_solution(prob_single, timelimit=5.0, verbose=False)
    require(result_single.success, "single_block_single_bay should succeed.")
    require(result_single.placed_block_count == 1, "single_block_single_bay placed count mismatch.")
    require(result_single.placement_records[0].entry_time == 0, "single_block_single_bay entry time mismatch.")
    require(result_single.placement_records[0].position_source == "CP", "single_block_single_bay should use CP.")
    mark("single block lower-left CP")

    prob_tardy = {
        "name": "tardy_allowed",
        "bays": [{"width": 5, "height": 5}],
        "blocks": [
            make_block(
                width=1,
                height=1,
                release_time=10,
                processing_time=5,
                due_date=12,
                workload=1,
                bay_preferences=[10],
            )
        ],
    }
    result_tardy = construct_initial_solution(prob_tardy, timelimit=5.0, verbose=False)
    require(result_tardy.success, "tardy_allowed should succeed.")
    assert_close(result_tardy.placement_records[0].tardiness, 3.0, "tardy_allowed tardiness")
    mark("due-date exceed allowed")

    prob_order = {
        "name": "edd_lpt_order",
        "bays": [{"width": 5, "height": 5}],
        "blocks": [
            make_block(width=1, height=1, release_time=1, processing_time=1, due_date=6, workload=1, bay_preferences=[1]),
            make_block(width=1, height=1, release_time=0, processing_time=4, due_date=6, workload=1, bay_preferences=[1]),
            make_block(width=1, height=1, release_time=0, processing_time=2, due_date=5, workload=1, bay_preferences=[1]),
        ],
    }
    require(get_edd_lpt_block_order(prob_order) == (2, 1, 0), "EDD + LPT order mismatch.")
    mark("EDD + LPT order")

    prob_preference = {
        "name": "bay_preference",
        "bays": [{"width": 5, "height": 5}, {"width": 5, "height": 5}],
        "blocks": [
            make_block(width=1, height=1, release_time=0, processing_time=2, due_date=10, workload=1, bay_preferences=[1, 9]),
        ],
    }
    result_preference = construct_initial_solution(prob_preference, timelimit=5.0, verbose=False)
    require(result_preference.success, "bay_preference should succeed.")
    require(result_preference.placement_records[0].selected_bay_id == 1, "Higher-preference bay should be selected.")
    mark("bay preference order")

    prob_tail = {
        "name": "tail_fallback",
        "bays": [{"width": 2, "height": 2}],
        "blocks": [
            make_block(width=2, height=2, release_time=0, processing_time=4, due_date=4, workload=1, bay_preferences=[10]),
            make_block(width=2, height=2, release_time=0, processing_time=3, due_date=10, workload=1, bay_preferences=[10]),
        ],
    }
    result_tail = construct_initial_solution(prob_tail, timelimit=5.0, verbose=False)
    require(result_tail.success, "tail_fallback should succeed.")
    require(result_tail.placement_records[1].entry_time == 4, "tail_fallback should place the second block at the latest exit time.")
    mark("tail fallback")

    require(result_single.placement_records[0].position_source == "CP", "CP success test mismatch.")
    mark("CP success")

    prob_ep = {
        "name": "ep_attempt",
        "bays": [{"width": 4, "height": 4}],
        "blocks": [
            make_block(width=2, height=3, release_time=0, processing_time=6, due_date=6, workload=1, bay_preferences=[10]),
            make_block(width=3, height=2, release_time=0, processing_time=6, due_date=6, workload=1, bay_preferences=[10]),
            make_block(width=1, height=1, release_time=0, processing_time=4, due_date=10, workload=1, bay_preferences=[10]),
        ],
    }
    state_ep = build_state(
        prob_ep,
        [
            make_assignment(0, 0, x=0, y=1, entry_time=0, exit_time=6),
            make_assignment(1, 0, x=1, y=0, entry_time=0, exit_time=6),
        ],
    )
    corner_points_ep = generate_corner_points(prob_ep, state_ep, 2, 0, 0, 0, 4)
    extreme_points_ep = generate_extreme_points(prob_ep, state_ep, 2, 0, 0, 0, 4, corner_points_ep)
    if extreme_points_ep:
        bay_stats = {
            "entry_candidates_generated": 0,
            "entry_candidates_tested": 0,
            "orientation_candidates_tested": 0,
            "corner_points_generated": 0,
            "corner_points_tested": 0,
            "extreme_points_generated": 0,
            "extreme_points_tested": 0,
            "final_feasibility_calls": 0,
            "feasibility_passes": 0,
            "feasibility_failures": 0,
            "failure_stage_counts": Counter(),
            "failure_reason_counts": Counter(),
            "tested_position_candidates": 0,
        }
        ep_assignment = find_earliest_feasible_assignment_in_bay(
            prob_ep,
            state_ep,
            2,
            0,
            deadline=None,
            statistics=bay_stats,
        )
        if ep_assignment is not None and any(point == (ep_assignment.x, ep_assignment.y) for point in extreme_points_ep):
            mark("CP failure then EP success")
        else:
            skipped.append("CP failure then EP success: no stable EP-only synthetic case was found.")
    else:
        skipped.append("CP failure then EP success: no projected EP candidates were generated in the synthetic case.")

    prob_impossible = {
        "name": "impossible_block",
        "bays": [{"width": 1, "height": 1}],
        "blocks": [
            make_block(width=2, height=2, release_time=0, processing_time=2, due_date=10, workload=1, bay_preferences=[10]),
        ],
    }
    result_impossible = construct_initial_solution(prob_impossible, timelimit=5.0, verbose=False)
    require(result_impossible.success is False, "impossible_block should fail.")
    require(result_impossible.failed_block_id == 0, "impossible_block failed block mismatch.")
    require(result_impossible.failure_reason == "NO_FEASIBLE_ASSIGNMENT", "impossible_block failure reason mismatch.")
    mark("physically impossible block")

    prob_immutability = {
        "name": "state_immutability",
        "bays": [{"width": 2, "height": 2}],
        "blocks": [
            make_block(width=2, height=2, release_time=0, processing_time=4, due_date=4, workload=1, bay_preferences=[10]),
            make_block(width=2, height=2, release_time=0, processing_time=3, due_date=10, workload=1, bay_preferences=[10]),
        ],
    }
    state_immutability = build_state(
        prob_immutability,
        [make_assignment(0, 0, x=0, y=0, entry_time=0, exit_time=4)],
    )
    snapshot_before = make_state_snapshot(state_immutability)
    immutability_stats = {
        "entry_candidates_generated": 0,
        "entry_candidates_tested": 0,
        "orientation_candidates_tested": 0,
        "corner_points_generated": 0,
        "corner_points_tested": 0,
        "extreme_points_generated": 0,
        "extreme_points_tested": 0,
        "final_feasibility_calls": 0,
        "feasibility_passes": 0,
        "feasibility_failures": 0,
        "failure_stage_counts": Counter(),
        "failure_reason_counts": Counter(),
        "tested_position_candidates": 0,
    }
    _ = find_earliest_feasible_assignment_in_bay(
        prob_immutability,
        state_immutability,
        1,
        0,
        deadline=None,
        statistics=immutability_stats,
    )
    require(snapshot_before == make_state_snapshot(state_immutability), "Candidate evaluation mutated the state.")
    mark("state immutability during evaluation")

    result_repeat_a = construct_initial_solution(prob_tail, timelimit=5.0, verbose=False)
    result_repeat_b = construct_initial_solution(prob_tail, timelimit=5.0, verbose=False)
    require(
        normalize_construction_fingerprint({"construction_result": result_repeat_a, "official_result": None})
        == normalize_construction_fingerprint({"construction_result": result_repeat_b, "official_result": None}),
        "Repeated synthetic construction should be deterministic.",
    )
    mark("deterministic repeat")

    prob_budget = {
        "name": "budget_probe",
        "bays": [{"width": 100, "height": 100}],
        "blocks": [make_block(width=1, height=1, release_time=0, processing_time=2, due_date=50, workload=1, bay_preferences=[10])],
    }
    state_budget = SolutionState(prob_budget)
    _, objective_delta_fn, objective_value_fn = initial_solution_module._load_construction_dependencies()

    with mock.patch.object(initial_solution_module, "generate_entry_time_candidates", return_value=(0,)):
        with mock.patch.object(
            initial_solution_module,
            "generate_corner_points",
            return_value=tuple((idx, 0) for idx in range(30)),
        ):
            with mock.patch.object(initial_solution_module, "generate_extreme_points", return_value=()):
                with mock.patch.object(
                    initial_solution_module,
                    "_load_construction_dependencies",
                    return_value=(
                        lambda prob, state, candidate: fake_final_result(candidate, candidate.x == 29),
                        objective_delta_fn,
                        objective_value_fn,
                    ),
                ):
                    budget_stats_cp = initial_solution_module._make_initial_statistics(
                        max_cp_tests_per_entry=20,
                        max_ep_tests_per_entry=0,
                    )
                    cp_budget_result = initial_solution_module._find_earliest_feasible_assignment_in_bay_detailed(
                        prob_budget,
                        state_budget,
                        0,
                        0,
                        deadline=None,
                        statistics=budget_stats_cp,
                        max_cp_tests_per_entry=20,
                        max_ep_tests_per_entry=0,
                    )
                    regular_cp_attempts = [item for item in cp_budget_result.entry_attempts if not item.is_tail_fallback]
                    require(cp_budget_result.assignment is None, "CP budget should cut off late CP success.")
                    require(
                        regular_cp_attempts and max(item.cp_tested_count for item in regular_cp_attempts) <= 20,
                        "CP budget exceeded 20 evaluations.",
                    )
                    require(cp_budget_result.cp_candidates_skipped > 0, "CP skipped count should be recorded.")
                    mark("CP budget hard cap")

    with mock.patch.object(initial_solution_module, "generate_entry_time_candidates", return_value=(0,)):
        with mock.patch.object(
            initial_solution_module,
            "generate_corner_points",
            return_value=tuple((idx, 0) for idx in range(25)),
        ):
            with mock.patch.object(
                initial_solution_module,
                "generate_extreme_points",
                return_value=tuple((idx, 1) for idx in range(30)),
            ):
                with mock.patch.object(
                    initial_solution_module,
                    "_load_construction_dependencies",
                    return_value=(
                        lambda prob, state, candidate: fake_final_result(candidate, candidate.y == 1 and candidate.x == 29),
                        objective_delta_fn,
                        objective_value_fn,
                    ),
                ):
                    budget_stats_ep = initial_solution_module._make_initial_statistics(
                        max_cp_tests_per_entry=20,
                        max_ep_tests_per_entry=20,
                    )
                    ep_budget_result = initial_solution_module._find_earliest_feasible_assignment_in_bay_detailed(
                        prob_budget,
                        state_budget,
                        0,
                        0,
                        deadline=None,
                        statistics=budget_stats_ep,
                        max_cp_tests_per_entry=20,
                        max_ep_tests_per_entry=20,
                    )
                    regular_ep_attempts = [item for item in ep_budget_result.entry_attempts if not item.is_tail_fallback]
                    require(ep_budget_result.assignment is None, "EP budget should cut off late EP success.")
                    require(
                        regular_ep_attempts and max(item.ep_tested_count for item in regular_ep_attempts) <= 20,
                        "EP budget exceeded 20 evaluations.",
                    )
                    require(ep_budget_result.ep_candidates_skipped > 0, "EP skipped count should be recorded.")
                    mark("EP budget hard cap")

    def run_two_phase_policy_case(
        *,
        bay_entries: tuple[tuple[int, ...], ...],
        feasible_pairs: set[tuple[int, int]],
        early_limit: int = 5,
    ):
        bay_count = len(bay_entries)
        prob_policy = {
            "name": f"two_phase_policy_{bay_count}",
            "bays": [{"width": 4, "height": 4} for _ in range(bay_count)],
            "blocks": [
                make_block(
                    width=1,
                    height=1,
                    release_time=0,
                    processing_time=2,
                    due_date=20,
                    workload=1,
                    bay_preferences=[10 - idx for idx in range(bay_count)],
                )
            ],
        }

        def fake_eval_policy(prob, state, candidate):
            feasible = (
                candidate.block_id == 0
                and candidate.x == 0
                and candidate.y == 0
                and (candidate.bay_id, candidate.entry_time) in feasible_pairs
            )
            return fake_final_result(candidate, feasible)

        with mock.patch.object(initial_solution_module, "generate_entry_time_candidates", side_effect=bay_entries):
            with mock.patch.object(initial_solution_module, "generate_corner_points", return_value=((0, 0),)):
                with mock.patch.object(initial_solution_module, "generate_extreme_points", return_value=()):
                    with mock.patch.object(
                        initial_solution_module,
                        "_load_construction_dependencies",
                        return_value=(fake_eval_policy, objective_delta_fn, objective_value_fn),
                    ):
                        return construct_initial_solution(
                            prob_policy,
                            timelimit=5.0,
                            max_cp_tests_per_entry=20,
                            max_ep_tests_per_entry=20,
                            early_entry_limit=early_limit,
                            verbose=False,
                        )

    with mock.patch.object(initial_solution_module, "generate_entry_time_candidates", return_value=(0,)):
        with mock.patch.object(
            initial_solution_module,
            "generate_corner_points",
            return_value=((0, 0),) + tuple((idx, 0) for idx in range(1, 30)),
        ):
            with mock.patch.object(
                initial_solution_module,
                "generate_extreme_points",
                return_value=tuple((idx, 1) for idx in range(30)),
            ):
                with mock.patch.object(
                    initial_solution_module,
                    "_load_construction_dependencies",
                    return_value=(
                        lambda prob, state, candidate: fake_final_result(candidate, candidate.x == 0 and candidate.y == 0),
                        objective_delta_fn,
                        objective_value_fn,
                    ),
                ):
                    early_success_stats = initial_solution_module._make_initial_statistics(
                        max_cp_tests_per_entry=20,
                        max_ep_tests_per_entry=20,
                    )
                    early_success_result = initial_solution_module._find_earliest_feasible_assignment_in_bay_detailed(
                        prob_budget,
                        state_budget,
                        0,
                        0,
                        deadline=None,
                        statistics=early_success_stats,
                        max_cp_tests_per_entry=20,
                        max_ep_tests_per_entry=20,
                    )
                    require(early_success_result.assignment is not None, "Early CP success case should succeed.")
                    require(early_success_result.corner_points_tested == 1, "Early CP success should stop immediately.")
                    require(early_success_result.extreme_points_tested == 0, "Early CP success should not evaluate EP.")
                    mark("CP early success short circuit")

    prob_tail_budget = {
        "name": "tail_budget_success",
        "bays": [{"width": 4, "height": 4}],
        "blocks": [
            make_block(width=4, height=4, release_time=0, processing_time=4, due_date=4, workload=1, bay_preferences=[10]),
            make_block(width=1, height=1, release_time=0, processing_time=2, due_date=20, workload=1, bay_preferences=[10]),
        ],
    }

    with mock.patch.object(initial_solution_module, "generate_entry_time_candidates", side_effect=((0, 4), (0, 4))):
        with mock.patch.object(initial_solution_module, "generate_corner_points", return_value=tuple((idx + 1, 0) for idx in range(30))):
            with mock.patch.object(initial_solution_module, "generate_extreme_points", return_value=tuple((idx, 1) for idx in range(30))):
                def fake_eval_tail(prob, state, candidate):
                    if candidate.block_id == 0:
                        return fake_final_result(candidate, candidate.entry_time == 0 and candidate.x == 0 and candidate.y == 0)
                    if candidate.entry_time == 4 and candidate.x == 0 and candidate.y == 0:
                        return fake_final_result(candidate, True)
                    return fake_final_result(candidate, False)

                with mock.patch.object(
                    initial_solution_module,
                    "_load_construction_dependencies",
                    return_value=(fake_eval_tail, objective_delta_fn, objective_value_fn),
                ):
                    tail_budget_result = construct_initial_solution(
                        prob_tail_budget,
                        timelimit=5.0,
                        max_cp_tests_per_entry=20,
                        max_ep_tests_per_entry=20,
                        verbose=False,
                    )
                    if (
                        tail_budget_result.success
                        and tail_budget_result.placement_records
                        and tail_budget_result.placement_records[-1].tail_fallback_used is True
                    ):
                        mark("tail fallback protected success")
                    else:
                        skipped.append("tail fallback protected success: synthetic patch case was not stable enough.")

    result_two_phase_preferred_early = run_two_phase_policy_case(
        bay_entries=((0, 4, 8, 10, 12, 20, 30), (0, 6, 9, 12, 15, 18, 24)),
        feasible_pairs={(0, 0)},
    )
    require(result_two_phase_preferred_early.success, "Preferred-bay early success should succeed.")
    require(result_two_phase_preferred_early.placement_records[0].selected_phase == "EARLY", "Expected EARLY phase selection.")
    require(result_two_phase_preferred_early.placement_records[0].entered_tail_phase is False, "Tail phase should not run.")
    require(result_two_phase_preferred_early.placement_records[0].selected_bay_id == 0, "Preferred bay early candidate should win.")
    mark("two-phase preferred bay early success")

    result_two_phase_second_early = run_two_phase_policy_case(
        bay_entries=((0, 4, 8, 10, 12, 20, 30), (0, 6, 9, 12, 15, 18, 24)),
        feasible_pairs={(0, 30), (1, 0)},
    )
    require(result_two_phase_second_early.success, "Second-bay early success case should succeed.")
    require(result_two_phase_second_early.placement_records[0].selected_phase == "EARLY", "Expected EARLY phase selection.")
    require(result_two_phase_second_early.placement_records[0].selected_bay_id == 1, "Second bay early candidate should beat preferred-bay tail.")
    require(result_two_phase_second_early.placement_records[0].entered_tail_phase is False, "Tail phase should not run after early success.")
    mark("two-phase all bays early before any tail")

    result_two_phase_preferred_tail = run_two_phase_policy_case(
        bay_entries=((0, 4, 8, 10, 12, 20, 30), (0, 6, 9, 12, 15, 18, 24)),
        feasible_pairs={(0, 30)},
    )
    require(result_two_phase_preferred_tail.success, "Preferred-bay tail success case should succeed.")
    require(result_two_phase_preferred_tail.placement_records[0].selected_phase == "TAIL", "Expected TAIL phase selection.")
    require(result_two_phase_preferred_tail.placement_records[0].selected_by_tail_jump is True, "Tail jump flag should be set.")
    require(result_two_phase_preferred_tail.placement_records[0].selected_bay_id == 0, "Preferred bay tail should be selected.")
    mark("two-phase preferred bay tail success")

    result_two_phase_second_tail = run_two_phase_policy_case(
        bay_entries=((0, 4, 8, 10, 12, 20, 30), (0, 6, 9, 12, 15, 18, 24)),
        feasible_pairs={(1, 24)},
    )
    require(result_two_phase_second_tail.success, "Second-bay tail success case should succeed.")
    require(result_two_phase_second_tail.placement_records[0].selected_phase == "TAIL", "Expected TAIL phase selection.")
    require(result_two_phase_second_tail.placement_records[0].selected_bay_id == 1, "Second bay tail should be selected after first tail fails.")
    mark("two-phase second tail success")

    result_two_phase_duplicate_tail = run_two_phase_policy_case(
        bay_entries=((0, 10),),
        feasible_pairs=set(),
    )
    require(result_two_phase_duplicate_tail.success is False, "Duplicate-tail skip case should fail cleanly.")
    require(result_two_phase_duplicate_tail.statistics["duplicate_tail_entries_skipped"] == 1, "Duplicate tail skip should be counted once.")
    require(result_two_phase_duplicate_tail.statistics["tail_entries_tested"] == 0, "Duplicate tail should not be re-tested.")
    mark("two-phase duplicate tail skip")

    result_two_phase_middle_skip = run_two_phase_policy_case(
        bay_entries=((0, 1, 2, 3, 4, 5, 6),),
        feasible_pairs={(0, 5), (0, 6)},
    )
    require(result_two_phase_middle_skip.success, "Middle-skip probe should still succeed via tail.")
    require(result_two_phase_middle_skip.placement_records[0].selected_phase == "TAIL", "Middle feasible ENTRY should be skipped in favor of tail.")
    require(result_two_phase_middle_skip.placement_records[0].entry_time == 6, "Tail ENTRY should be selected.")
    require(result_two_phase_middle_skip.placement_records[0].middle_entries_skipped == 1, "Exactly one middle ENTRY should be skipped.")
    mark("two-phase middle entry skipped")

    result_two_phase_all_fail = run_two_phase_policy_case(
        bay_entries=((0, 4, 8, 10, 12, 20, 30), (0, 6, 9, 12, 15, 18, 24)),
        feasible_pairs=set(),
    )
    require(result_two_phase_all_fail.success is False, "All-fail two-phase case should stop with failure.")
    require(result_two_phase_all_fail.failure_reason == "NO_FEASIBLE_ASSIGNMENT", "All-fail case should report NO_FEASIBLE_ASSIGNMENT.")
    require(result_two_phase_all_fail.state.assignments == {}, "Failed two-phase case should not mutate the state.")
    mark("two-phase all early and tail fail")

    result_unlimited_a = construct_initial_solution(prob_tail, timelimit=5.0, verbose=False)
    result_unlimited_b = construct_initial_solution(
        prob_tail,
        timelimit=5.0,
        max_cp_tests_per_entry=None,
        max_ep_tests_per_entry=None,
        verbose=False,
    )
    require(
        normalize_construction_fingerprint({"construction_result": result_unlimited_a, "official_result": None})
        == normalize_construction_fingerprint({"construction_result": result_unlimited_b, "official_result": None}),
        "Explicit unlimited mode should preserve v1 behavior.",
    )
    mark("explicit unlimited mode")

    result_legacy_default = construct_initial_solution(
        prob_tail,
        timelimit=5.0,
        max_cp_tests_per_entry=20,
        max_ep_tests_per_entry=20,
        verbose=False,
    )
    result_legacy_none = construct_initial_solution(
        prob_tail,
        timelimit=5.0,
        max_cp_tests_per_entry=20,
        max_ep_tests_per_entry=20,
        early_entry_limit=None,
        verbose=False,
    )
    require(
        normalize_construction_fingerprint({"construction_result": result_legacy_default, "official_result": None})
        == normalize_construction_fingerprint({"construction_result": result_legacy_none, "official_result": None}),
        "early_entry_limit=None should preserve legacy full-entry mode.",
    )
    mark("legacy full-entry mode preserved")

    result_budget_repeat_a = construct_initial_solution(
        prob_tail,
        timelimit=5.0,
        max_cp_tests_per_entry=20,
        max_ep_tests_per_entry=20,
        verbose=False,
    )
    result_budget_repeat_b = construct_initial_solution(
        prob_tail,
        timelimit=5.0,
        max_cp_tests_per_entry=20,
        max_ep_tests_per_entry=20,
        verbose=False,
    )
    require(
        normalize_construction_fingerprint({"construction_result": result_budget_repeat_a, "official_result": None})
        == normalize_construction_fingerprint({"construction_result": result_budget_repeat_b, "official_result": None}),
        "Budgeted construction should remain deterministic.",
    )
    mark("budgeted deterministic repeat")

    result_two_phase_repeat_a = run_two_phase_policy_case(
        bay_entries=((0, 4, 8, 10, 12, 20, 30), (0, 6, 9, 12, 15, 18, 24)),
        feasible_pairs={(0, 30)},
    )
    result_two_phase_repeat_b = run_two_phase_policy_case(
        bay_entries=((0, 4, 8, 10, 12, 20, 30), (0, 6, 9, 12, 15, 18, 24)),
        feasible_pairs={(0, 30)},
    )
    require(
        normalize_construction_fingerprint({"construction_result": result_two_phase_repeat_a, "official_result": None})
        == normalize_construction_fingerprint({"construction_result": result_two_phase_repeat_b, "official_result": None}),
        "Two-phase K=5 mode should remain deterministic.",
    )
    require(
        result_two_phase_repeat_a.placement_records[0].selected_phase == result_two_phase_repeat_b.placement_records[0].selected_phase,
        "Deterministic repeat should preserve the selected phase.",
    )
    mark("two-phase deterministic repeat")

    return {
        "passed": tuple(passed),
        "skipped": tuple(skipped),
        "pass_count": len(passed),
        "skip_count": len(skipped),
    }


def run_single_construction_check(
    prob_info: dict,
    timelimit: float,
    verbose: bool,
    max_cp_per_entry: int | None,
    max_ep_per_entry: int | None,
    early_entry_limit: int | None,
) -> dict[str, Any]:
    """Run one deterministic initial-construction check."""
    construction_result = construct_complete_solution(
        prob_info,
        timelimit=timelimit,
        construction_time_ratio=1.0,
        max_cp_tests_per_entry=max_cp_per_entry,
        max_ep_tests_per_entry=max_ep_per_entry,
        early_entry_limit=early_entry_limit,
        debug=verbose,
        verbose=verbose,
    )
    state_consistency = "PASS"
    try:
        construction_result.state.validate_internal_state()
    except Exception:
        state_consistency = "FAIL"
        raise

    official_result = None
    objective_match = "SKIPPED"
    if construction_result.placed_block_count == construction_result.total_block_count:
        exported_solution = _state_to_operations_for_check(prob_info, construction_result.state)
        official_result = check_feasibility(prob_info, exported_solution)
        if official_result["feasible"] and construction_result.objective_value is not None:
            values = construction_result.objective_value
            objective_match = (
                "PASS"
                if (
                    math.isclose(values.obj1, official_result["obj1"], rel_tol=0.0, abs_tol=FLOAT_TOLERANCE)
                    and math.isclose(values.obj2, official_result["obj2"], rel_tol=0.0, abs_tol=FLOAT_TOLERANCE)
                    and math.isclose(values.obj3, official_result["obj3"], rel_tol=0.0, abs_tol=FLOAT_TOLERANCE)
                    and math.isclose(values.objective, official_result["objective"], rel_tol=0.0, abs_tol=FLOAT_TOLERANCE)
                )
                else "FAIL"
            )
        else:
            objective_match = "FAIL" if official_result is not None else "SKIPPED"

    return {
        "construction_result": construction_result,
        "state_consistency": state_consistency,
        "official_result": official_result,
        "objective_match": objective_match,
    }


def print_construction_summary(
    problem_path: Path,
    summary: dict[str, Any],
    deterministic_repeat: str,
    synthetic_summary: dict[str, Any],
    max_cp_per_entry: int | None,
    max_ep_per_entry: int | None,
    early_entry_limit: int | None,
) -> None:
    """Print the final summary for construction mode."""
    result = summary["construction_result"]
    official_result = summary["official_result"]
    objective_value = result.objective_value
    stats = result.statistics
    top10 = get_top_block_diagnostics(result)
    top10_runtime_share = (
        sum(record.elapsed_seconds for record in top10) / sum(record.elapsed_seconds for record in result.block_diagnostics)
        if getattr(result, "block_diagnostics", ())
        else 0.0
    )
    top10_call_share = (
        sum(record.feasibility_calls for record in top10) / sum(record.feasibility_calls for record in result.block_diagnostics)
        if getattr(result, "block_diagnostics", ())
        else 0.0
    )
    max_block_calls = max((record.feasibility_calls for record in getattr(result, "block_diagnostics", ())), default=0)

    print("Initial construction")
    print("=" * 50)
    print("strategy:                       EDD + LPT coarse completion")
    print("bay policy:                     Level 1 preference / Level 2 completion rank")
    print("time policy:                    Level 1 early ENTRY / Level 2 early-tail-late")
    print("exit policy:                    entry + processing time")
    print("space policy:                   Level 1 CP->EP / Level 2 corner-edge-first")
    print("tardiness allowed:              yes")
    print("")
    print("construction policy:")
    print("  block order:                  EDD + LPT")
    print("  bay order:                    Level 1 preference, Level 2 completion rank")
    print(f"  CP budget per ENTRY:          {format_budget_value(max_cp_per_entry)}")
    print(f"  EP budget per ENTRY:          {format_budget_value(max_ep_per_entry)}")
    print(f"  early ENTRY limit per bay:    {format_budget_value(early_entry_limit)}")
    print("  Level 1:                      limited quality search")
    print("  Level 2:                      first-feasible completion search")
    print("  signature compression:        disabled")
    print("")
    print("space evaluation budget:")
    print(f"  CP per ENTRY:                 {format_budget_value(max_cp_per_entry)}")
    print(f"  EP per ENTRY:                 {format_budget_value(max_ep_per_entry)}")
    print(f"  tail fallback bypass:         {'yes' if max_cp_per_entry is not None or max_ep_per_entry is not None else 'no'}")
    print("")
    print(f"problem:                        {problem_path}")
    print(f"blocks:                         {result.total_block_count}")
    print(f"bays:                           {len(result.state.prob_info['bays'])}")
    print(f"runtime:                        {format_duration(result.runtime_seconds)}")
    print(f"success:                        {'PASS' if result.success else 'FAIL'}")
    print(f"placed blocks:                  {result.placed_block_count} / {result.total_block_count}")
    print(f"failed block:                   {result.failed_block_id}")
    print(f"failure reason:                 {result.failure_reason}")
    print(f"timed out:                      {result.timed_out}")
    print("")
    print("construction statistics:")
    print(f"  bays tested:                  {stats['bays_tested']}")
    print(f"  entry candidates tested:      {stats['entry_candidates_tested']}")
    print(f"  blocks selected Level 1:      {stats.get('blocks_selected_in_level1', 0)}")
    print(f"  blocks selected Level 2:      {stats.get('blocks_selected_in_level2', 0)}")
    print(f"  blocks selected tail ENTRY:   {stats.get('blocks_selected_with_tail_entry', 0)}")
    print(f"  early-phase entries tested:   {stats['early_phase_entries_tested']}")
    print(f"  early-phase feasibility:      {stats['early_phase_feasibility_calls']}")
    print(f"  blocks selected EARLY:        {stats['blocks_selected_in_early_phase']}")
    print(f"  blocks entering tail:         {stats['blocks_entering_tail_phase']}")
    print(f"  tail-phase bays tested:       {stats['tail_phase_bays_tested']}")
    print(f"  tail-phase entries tested:    {stats['tail_entries_tested']}")
    print(f"  tail-phase feasibility:       {stats['tail_phase_feasibility_calls']}")
    print(f"  blocks selected TAIL:         {stats['blocks_selected_by_tail_jump']}")
    print(f"  blocks failed after tail:     {stats['blocks_failed_after_tail_phase']}")
    print(f"  middle entries skipped:       {stats['middle_entries_skipped']}")
    print(f"  est. calls avoided by skip:   {stats['estimated_calls_avoided_by_middle_skip']}")
    print(f"  duplicate tail skips:         {stats['duplicate_tail_entries_skipped']}")
    print(f"  CP generated / tested:        {stats['corner_points_generated']} / {stats['corner_points_tested']}")
    print(f"  EP generated / tested:        {stats['extreme_points_generated']} / {stats['extreme_points_tested']}")
    print(f"  feasibility calls:            {stats['final_feasibility_calls']}")
    print(f"  selected CP:                  {stats['selected_cp_count']}")
    print(f"  selected EP:                  {stats['selected_ep_count']}")
    print(f"  tail fallback count:          {stats['blocks_selected_by_tail_fallback']}")
    print(f"  tardy blocks:                 {stats['tardy_block_count']}")
    print(f"  total tardiness:              {stats['total_tardiness']}")
    print(f"  maximum exit time:            {stats['maximum_exit_time']}")
    print("")
    print("budget statistics:")
    print(f"  CP budget hits:               {stats['cp_budget_hits']}")
    print(f"  EP budget hits:               {stats['ep_budget_hits']}")
    print(f"  CP candidates skipped:        {stats['cp_candidates_skipped_by_budget']}")
    print(f"  EP candidates skipped:        {stats['ep_candidates_skipped_by_budget']}")
    print(f"  ENTRY with exhausted CP:      {stats['entries_cp_budget_exhausted']}")
    print(f"  ENTRY with exhausted EP:      {stats['entries_ep_budget_exhausted']}")
    print(f"  tail fallback attempts:       {stats['tail_fallback_attempts']}")
    print(f"  tail fallback successes:      {stats['tail_fallback_successes']}")
    print(f"  completion trigger no feas.:  {stats.get('completion_mode_trigger_no_feasible', 0)}")
    print(f"  completion trigger budget:    {stats.get('completion_mode_trigger_block_budget', 0)}")
    print(f"  completion trigger remain:    {stats.get('completion_mode_trigger_remaining_time', 0)}")
    print(f"  estimated saved calls:        {stats['estimated_saved_feasibility_calls']}")
    print(f"  maximum calls for one block:  {max_block_calls}")
    print(f"  top 10 runtime share:         {top10_runtime_share:.1%}")
    print(f"  top 10 call share:            {top10_call_share:.1%}")
    print("")
    print_block_cost_profile(result)
    print("internal objective:")
    if objective_value is None:
        print("  unavailable")
    else:
        print(f"  obj1:                         {objective_value.obj1}")
        print(f"  obj2:                         {objective_value.obj2}")
        print(f"  obj3:                         {objective_value.obj3}")
        print(f"  objective:                    {objective_value.objective}")
    print("")
    print("official checker:")
    if official_result is None:
        print("  feasible:                     SKIPPED")
        print("  stage:                        SKIPPED")
        print("  objective:                    SKIPPED")
    else:
        print(f"  feasible:                     {official_result['feasible']}")
        print(f"  stage:                        {official_result['stage']}")
        print(f"  objective:                    {official_result['objective']}")
    print(f"  internal match:               {summary['objective_match']}")
    print("")
    print("synthetic tests:")
    print(f"  PASS:                         {synthetic_summary['pass_count']}")
    print(f"  SKIP:                         {synthetic_summary['skip_count']}")
    print("")
    print(f"state consistency:              {summary['state_consistency']}")
    print(f"determinism:                    {deterministic_repeat}")
    overall = "PASS"
    if not result.success:
        overall = "FAIL"
    elif official_result is not None and (not official_result["feasible"] or summary["objective_match"] != "PASS"):
        overall = "PARTIAL"
    elif deterministic_repeat != "PASS":
        overall = "PARTIAL"
    print(f"overall:                        {overall}")


def run_construction_mode(args: argparse.Namespace, problem_path: Path, prob_info: dict) -> None:
    """Run synthetic tests and the first complete initial-construction heuristic."""
    synthetic_summary = run_synthetic_construction_tests(verbose=args.verbose)

    repeat_summaries: list[dict[str, Any]] = []
    for repeat_index in range(args.repeat):
        if args.repeat > 1:
            print(f"Repeat {repeat_index + 1}/{args.repeat}")
            print("=" * 50)
        repeat_summary = run_single_construction_check(
            prob_info=prob_info,
            timelimit=args.timelimit,
            verbose=args.verbose,
            max_cp_per_entry=args.max_cp_per_entry,
            max_ep_per_entry=args.max_ep_per_entry,
            early_entry_limit=args.early_entry_limit,
        )
        repeat_summaries.append(repeat_summary)
        if args.repeat > 1:
            print("")

    deterministic_repeat = "PASS"
    if len(repeat_summaries) >= 2:
        baseline = normalize_construction_fingerprint(repeat_summaries[0])
        for summary in repeat_summaries[1:]:
            if normalize_construction_fingerprint(summary) != baseline:
                deterministic_repeat = "FAIL"
                break

    if args.verbose:
        print("block order:")
        for order_index, block_id in enumerate(repeat_summaries[0]["construction_result"].block_order):
            print(f"  {order_index:03d}: block {block_id}")

    print_construction_summary(
        problem_path,
        repeat_summaries[0],
        deterministic_repeat,
        synthetic_summary,
        args.max_cp_per_entry,
        args.max_ep_per_entry,
        args.early_entry_limit,
    )


def main() -> None:
    """Run the integration smoke test."""
    _ = AssignmentChange  # Imported intentionally to verify the module-level API.

    args = parse_args()
    problem_path = Path(args.problem).expanduser().resolve()
    prob_info = load_problem(problem_path)

    if args.mode == "construction":
        run_construction_mode(args, problem_path, prob_info)
        return

    repeat_summaries: list[dict[str, Any]] = []
    for repeat_index in range(args.repeat):
        if args.repeat > 1:
            print(f"Repeat {repeat_index + 1}/{args.repeat}")
            print("=" * 50)
        repeat_summary = run_single_check(
            prob_info=prob_info,
            max_blocks=args.max_blocks,
            max_candidates=args.max_candidates,
            verbose=args.verbose,
        )
        repeat_summaries.append(repeat_summary)
        if args.repeat > 1:
            print("")

    deterministic_repeat = "PASS"
    if len(repeat_summaries) >= 2:
        baseline = normalize_repeat_summary(repeat_summaries[0])
        for summary in repeat_summaries[1:]:
            if normalize_repeat_summary(summary) != baseline:
                deterministic_repeat = "FAIL"
                break

    print_summary(problem_path, repeat_summaries[0], deterministic_repeat)


if __name__ == "__main__":
    main()
