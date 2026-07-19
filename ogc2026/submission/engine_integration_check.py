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
import time
from collections import Counter
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

try:
    from .collision import evaluate_final_candidate_feasibility
    from .initial_solution import (
        Assignment,
        AssignmentChange,
        SolutionState,
        generate_candidate_placements,
    )
except ImportError:  # pragma: no cover - direct script execution
    from collision import evaluate_final_candidate_feasibility
    from initial_solution import (
        Assignment,
        AssignmentChange,
        SolutionState,
        generate_candidate_placements,
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the integration check."""
    parser = argparse.ArgumentParser(description="Run an integration smoke test for the submission engine.")
    parser.add_argument("--problem", required=True, help="Path to the problem JSON file.")
    parser.add_argument("--max-blocks", type=int, default=10, help="Maximum number of blocks to try to place.")
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=500,
        help="Maximum number of generated candidates to evaluate per block.",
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


def main() -> None:
    """Run the integration smoke test."""
    _ = AssignmentChange  # Imported intentionally to verify the module-level API.

    args = parse_args()
    problem_path = Path(args.problem).expanduser().resolve()
    prob_info = load_problem(problem_path)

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
