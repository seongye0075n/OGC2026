"""Cross-check the current submission engine against a baseline-generated fixture."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
from typing import Iterator

try:
    from .collision import evaluate_event_time_order, evaluate_final_candidate_feasibility
    from .initial_solution import Assignment, AssignmentChange, SolutionState
    from .objective import compute_objective_delta, compute_objective_value
    from .utils import check_feasibility
except ImportError:  # pragma: no cover - direct script execution
    from collision import evaluate_event_time_order, evaluate_final_candidate_feasibility
    from initial_solution import Assignment, AssignmentChange, SolutionState
    from objective import compute_objective_delta, compute_objective_value
    from utils import check_feasibility


FLOAT_TOLERANCE = 1e-9


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the baseline cross-check."""
    parser = argparse.ArgumentParser(
        description="Cross-check the submission engine with a baseline-generated feasible solution.",
    )
    parser.add_argument("--problem", required=True, help="Path to the problem JSON file.")
    parser.add_argument(
        "--timelimit",
        type=float,
        default=60.0,
        help="Baseline execution time limit in seconds.",
    )
    parser.add_argument(
        "--repair-mode",
        default="greedy",
        help="Baseline repair mode, if supported by baseline_greedy.greedyalgorithm().",
    )
    parser.add_argument(
        "--sample-blocks",
        type=int,
        default=20,
        help="Maximum number of blocks to use for reinsertion and zero-delta checks; 0 means all.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print detailed check results.")
    return parser.parse_args()


def load_problem(problem_path: Path) -> dict:
    """Load a problem instance JSON file."""
    with problem_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def make_state_snapshot(state: SolutionState) -> tuple[dict[int, Assignment], dict[int, frozenset[int]], dict[int, int | float]]:
    """Capture the state fields that must stay unchanged during read-only checks."""
    return (
        dict(state.assignments),
        {bay_id: frozenset(block_ids) for bay_id, block_ids in state.bay_blocks.items()},
        dict(state.bay_workloads),
    )


def make_solution_snapshot(solution: dict) -> dict:
    """Deep-copy a solution dict so later accidental mutation can be detected."""
    return deepcopy(solution)


def require(condition: bool, message: str) -> None:
    """Raise AssertionError when a required condition does not hold."""
    if not condition:
        raise AssertionError(message)


def format_duration(seconds: float) -> str:
    """Format a duration in seconds with fixed precision."""
    return f"{seconds:.6f}s"


def format_value(value) -> str:
    """Format values consistently for summary output."""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def compare_floats(lhs: float, rhs: float, tol: float = FLOAT_TOLERANCE) -> bool:
    """Compare floats with a small absolute tolerance."""
    return math.isclose(lhs, rhs, rel_tol=0.0, abs_tol=tol)


def print_kv(label: str, value) -> None:
    """Print one aligned summary line."""
    print(f"{label:<32} {value}")


def _load_module_from_path(module_name: str, module_path: Path):
    """Load one Python module from a specific file path."""
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create an import spec for {module_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def baseline_import_context(baseline_dir: Path) -> Iterator[object]:
    """
    Load baseline_greedy with its own local utils module bound as plain `utils`.

    This keeps baseline import usage confined to this script while avoiding any
    dependency from the submission modules onto the baseline package.
    """
    saved_utils = sys.modules.get("utils")
    saved_baseline = sys.modules.get("baseline_greedy")
    baseline_utils = _load_module_from_path("_baseline_utils_crosscheck", baseline_dir / "utils.py")
    sys.modules["utils"] = baseline_utils
    baseline_module = _load_module_from_path("_baseline_greedy_crosscheck", baseline_dir / "baseline_greedy.py")
    sys.modules["baseline_greedy"] = baseline_module
    try:
        yield baseline_module
    finally:
        if saved_utils is None:
            sys.modules.pop("utils", None)
        else:
            sys.modules["utils"] = saved_utils

        if saved_baseline is None:
            sys.modules.pop("baseline_greedy", None)
        else:
            sys.modules["baseline_greedy"] = saved_baseline


def run_baseline_solution(
    prob_info: dict,
    timelimit: float,
    repair_mode: str,
    baseline_dir: Path,
):
    """Execute the baseline greedy algorithm with its actual signature."""
    with baseline_import_context(baseline_dir) as baseline_module:
        start = time.perf_counter()
        solution = baseline_module.greedyalgorithm(
            prob_info,
            timelimit,
            repair_mode=repair_mode,
        )
        runtime = time.perf_counter() - start
    return solution, runtime


def _validate_plain_int(name: str, value) -> None:
    """Validate plain Python int values, excluding bool."""
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")


def _parse_solution_assignments(prob_info: dict, solution: dict) -> tuple[dict[int, Assignment], dict[str, int]]:
    """
    Reconstruct Assignment objects from a solution operations dict.

    The parsing follows the same integer-time interpretation as utils.check_feasibility().
    """
    if not isinstance(solution, dict):
        raise TypeError(f"solution must be a dict, got {type(solution).__name__}.")
    raw_operations = solution.get("operations")
    if not isinstance(raw_operations, dict):
        raise TypeError("solution['operations'] must be a dict.")

    n_blocks = len(prob_info["blocks"])
    duplicate_entries = 0
    duplicate_exits = 0
    unknown_types = 0
    entry_records: dict[int, dict] = {}
    exit_records: dict[int, dict] = {}

    for time_key, ops_at_time in raw_operations.items():
        try:
            event_time = int(time_key)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"operations key {time_key!r} cannot be converted to an integer time.") from exc
        if not isinstance(ops_at_time, list):
            raise TypeError(f"operations[{time_key!r}] must be a list, got {type(ops_at_time).__name__}.")

        for op in ops_at_time:
            if not isinstance(op, dict):
                raise TypeError(f"operations[{time_key!r}] contains a non-dict entry: {op!r}")
            for required_key in ("type", "block_id", "bay_id"):
                if required_key not in op:
                    raise ValueError(
                        f"operations[{time_key!r}] contains an op missing required key {required_key!r}: {op!r}"
                    )

            block_id = op["block_id"]
            bay_id = op["bay_id"]
            _validate_plain_int("block_id", block_id)
            _validate_plain_int("bay_id", bay_id)
            if not 0 <= block_id < n_blocks:
                raise ValueError(f"block_id {block_id} is out of range.")
            if not 0 <= bay_id < len(prob_info["bays"]):
                raise ValueError(f"bay_id {bay_id} is out of range.")

            op_type = op["type"]
            if op_type == "ENTRY":
                if block_id in entry_records:
                    duplicate_entries += 1
                    raise ValueError(f"Duplicate ENTRY operation found for block_id {block_id}.")
                orient_idx = op.get("orient_idx", 0)
                x = op.get("x", 0)
                y = op.get("y", 0)
                _validate_plain_int("orient_idx", orient_idx)
                _validate_plain_int("x", x)
                _validate_plain_int("y", y)
                entry_records[block_id] = {
                    "block_id": block_id,
                    "bay_id": bay_id,
                    "orient_idx": orient_idx,
                    "x": x,
                    "y": y,
                    "entry_time": event_time,
                }
            elif op_type == "EXIT":
                if block_id in exit_records:
                    duplicate_exits += 1
                    raise ValueError(f"Duplicate EXIT operation found for block_id {block_id}.")
                exit_records[block_id] = {
                    "block_id": block_id,
                    "bay_id": bay_id,
                    "exit_time": event_time,
                }
            else:
                unknown_types += 1
                raise ValueError(f"Unknown operation type {op_type!r} for block_id {block_id}.")

    assignments: dict[int, Assignment] = {}
    for block_id in range(n_blocks):
        if block_id not in entry_records:
            raise ValueError(f"Missing ENTRY operation for block_id {block_id}.")
        if block_id not in exit_records:
            raise ValueError(f"Missing EXIT operation for block_id {block_id}.")

        entry = entry_records[block_id]
        exit_record = exit_records[block_id]
        if entry["bay_id"] != exit_record["bay_id"]:
            raise ValueError(
                f"ENTRY/EXIT bay mismatch for block_id {block_id}: "
                f"{entry['bay_id']} != {exit_record['bay_id']}."
            )
        if entry["entry_time"] >= exit_record["exit_time"]:
            raise ValueError(
                f"ENTRY must precede EXIT for block_id {block_id}: "
                f"{entry['entry_time']} !< {exit_record['exit_time']}."
            )

        assignments[block_id] = Assignment(
            block_id=block_id,
            bay_id=entry["bay_id"],
            orient_idx=entry["orient_idx"],
            x=entry["x"],
            y=entry["y"],
            entry_time=entry["entry_time"],
            exit_time=exit_record["exit_time"],
        )

    return assignments, {
        "reconstructed_blocks": len(assignments),
        "duplicate_entries": duplicate_entries,
        "duplicate_exits": duplicate_exits,
        "unknown_types": unknown_types,
    }


def build_complete_state(prob_info: dict, assignments: dict[int, Assignment]) -> SolutionState:
    """Create a complete SolutionState from reconstructed assignments."""
    state = SolutionState(prob_info)
    for block_id in sorted(assignments):
        state.add_assignment(assignments[block_id])
    state.validate_internal_state()
    return state


def crosscheck_objective(prob_info: dict, state: SolutionState, official_result: dict, verbose: bool) -> dict:
    """Compare internal objective components with the official checker values."""
    internal_objective = compute_objective_value(prob_info, state)
    checks = {
        "obj1": compare_floats(internal_objective.obj1, official_result["obj1"]),
        "obj2": compare_floats(internal_objective.obj2, official_result["obj2"]),
        "obj3": compare_floats(internal_objective.obj3, official_result["obj3"]),
        "objective": compare_floats(internal_objective.objective, official_result["objective"]),
    }
    bay_loads_match = all(
        compare_floats(internal_objective.bay_loads[bay_id], float(state.bay_workloads[bay_id]))
        for bay_id in range(len(prob_info["bays"]))
    )
    completeness_ok = (
        internal_objective.is_complete is True
        and internal_objective.assigned_block_count == internal_objective.total_block_count
        and internal_objective.total_block_count == len(prob_info["blocks"])
    )

    if verbose:
        print("normalized_bay_loads:")
        for bay_id, value in enumerate(internal_objective.normalized_bay_loads):
            print(f"  bay {bay_id}: {value:.6f}")

    return {
        "internal": internal_objective,
        "checks": checks,
        "bay_loads_match": bay_loads_match,
        "completeness_ok": completeness_ok,
        "pass": all(checks.values()) and bay_loads_match and completeness_ok,
    }


def select_sample_block_ids(assignments: dict[int, Assignment], sample_blocks: int) -> list[int]:
    """Select deterministic block ids for sampled checks."""
    block_ids = sorted(assignments)
    if sample_blocks == 0 or sample_blocks >= len(block_ids):
        return block_ids
    return block_ids[:sample_blocks]


def run_reinsertion_checks(
    prob_info: dict,
    state: SolutionState,
    assignments: dict[int, Assignment],
    sample_block_ids: list[int],
    verbose: bool,
) -> dict:
    """Re-check known feasible assignments with the final candidate feasibility engine."""
    stage_counts: Counter[str] = Counter()
    failure_details: list[dict] = []
    state_unchanged = True
    pass_count = 0

    for block_id in sample_block_ids:
        candidate = assignments[block_id]
        before_snapshot = make_state_snapshot(state)
        result = evaluate_final_candidate_feasibility(prob_info, state, candidate)
        if make_state_snapshot(state) != before_snapshot:
            state_unchanged = False
            raise AssertionError(f"State changed during reinsertion check for block_id {block_id}.")

        if result.feasible and result.stage == "PASS":
            pass_count += 1
        else:
            stage_counts[result.stage] += 1
            failure_details.append(
                {
                    "block_id": block_id,
                    "stage": result.stage,
                    "failed_event_time": result.failed_event_time,
                    "failed_event_stage": result.failed_event_stage,
                    "reason": result.reason,
                }
            )
            if verbose:
                print(
                    f"[reinsertion] FAIL block={block_id} stage={result.stage} "
                    f"failed_event_time={result.failed_event_time} "
                    f"failed_event_stage={result.failed_event_stage} reason={result.reason}"
                )

    return {
        "checked_blocks": len(sample_block_ids),
        "pass_count": pass_count,
        "fail_count": len(sample_block_ids) - pass_count,
        "stage_counts": dict(stage_counts),
        "failure_details": failure_details,
        "state_unchanged": state_unchanged,
        "pass": pass_count == len(sample_block_ids) and state_unchanged,
    }


def collect_event_time_pairs(
    assignments: dict[int, Assignment],
    sample_block_ids: list[int],
) -> list[tuple[int, int]]:
    """
    Collect deterministic (bay_id, event_time) pairs for event-order checks.

    The check focuses on bays touched by the sampled blocks and includes every
    entry/exit time present in those bays.
    """
    sampled_bays = {assignments[block_id].bay_id for block_id in sample_block_ids}
    pairs = set()
    for assignment in assignments.values():
        if assignment.bay_id not in sampled_bays:
            continue
        pairs.add((assignment.bay_id, assignment.entry_time))
        pairs.add((assignment.bay_id, assignment.exit_time))
    return sorted(pairs)


def run_event_time_checks(
    prob_info: dict,
    state: SolutionState,
    event_time_pairs: list[tuple[int, int]],
    verbose: bool,
) -> dict:
    """Check whether a feasible EXIT-then-ENTRY order exists at each sampled event time."""
    stage_counts: Counter[str] = Counter()
    failure_details: list[dict] = []
    state_unchanged = True
    pass_count = 0

    for bay_id, event_time in event_time_pairs:
        before_snapshot = make_state_snapshot(state)
        result = evaluate_event_time_order(prob_info, state, bay_id, event_time, candidate=None)
        if make_state_snapshot(state) != before_snapshot:
            state_unchanged = False
            raise AssertionError(
                f"State changed during event-time order check for bay_id {bay_id}, event_time {event_time}."
            )

        if result.feasible and result.stage == "PASS":
            pass_count += 1
        else:
            stage_counts[result.stage] += 1
            failure_details.append(
                {
                    "bay_id": bay_id,
                    "event_time": event_time,
                    "stage": result.stage,
                    "reason": result.reason,
                    "failed_exit_block_ids": result.failed_exit_block_ids,
                    "failed_entry_block_ids": result.failed_entry_block_ids,
                }
            )
            if verbose:
                print(
                    f"[event-time] FAIL bay={bay_id} t={event_time} stage={result.stage} "
                    f"reason={result.reason} failed_exit={result.failed_exit_block_ids} "
                    f"failed_entry={result.failed_entry_block_ids}"
                )

    return {
        "checked_event_times": len(event_time_pairs),
        "pass_count": pass_count,
        "fail_count": len(event_time_pairs) - pass_count,
        "stage_counts": dict(stage_counts),
        "failure_details": failure_details,
        "state_unchanged": state_unchanged,
        "pass": pass_count == len(event_time_pairs) and state_unchanged,
    }


def run_zero_delta_checks(
    prob_info: dict,
    state: SolutionState,
    assignments: dict[int, Assignment],
    sample_block_ids: list[int],
    verbose: bool,
) -> dict:
    """Verify that replacing an assignment with an identical assignment yields zero objective delta."""
    failure_details: list[dict] = []
    state_unchanged = True
    pass_count = 0

    for block_id in sample_block_ids:
        assignment = assignments[block_id]
        change = AssignmentChange(
            block_id=block_id,
            old_assignment=assignment,
            new_assignment=assignment,
        )
        before_snapshot = make_state_snapshot(state)
        delta = compute_objective_delta(prob_info, state, change)
        if make_state_snapshot(state) != before_snapshot:
            state_unchanged = False
            raise AssertionError(f"State changed during zero-delta check for block_id {block_id}.")

        is_zero_delta = (
            delta.change_type == "REPLACE"
            and compare_floats(delta.delta_obj1, 0.0)
            and compare_floats(delta.delta_obj2, 0.0)
            and compare_floats(delta.delta_obj3, 0.0)
            and compare_floats(delta.delta_objective, 0.0)
        )
        if is_zero_delta:
            pass_count += 1
        else:
            failure_details.append(
                {
                    "block_id": block_id,
                    "change_type": delta.change_type,
                    "delta_obj1": delta.delta_obj1,
                    "delta_obj2": delta.delta_obj2,
                    "delta_obj3": delta.delta_obj3,
                    "delta_objective": delta.delta_objective,
                }
            )
            if verbose:
                print(
                    f"[zero-delta] FAIL block={block_id} change_type={delta.change_type} "
                    f"deltas=({delta.delta_obj1}, {delta.delta_obj2}, {delta.delta_obj3}, {delta.delta_objective})"
                )

    return {
        "checked_blocks": len(sample_block_ids),
        "pass_count": pass_count,
        "fail_count": len(sample_block_ids) - pass_count,
        "failure_details": failure_details,
        "state_unchanged": state_unchanged,
        "pass": pass_count == len(sample_block_ids) and state_unchanged,
    }


def compute_large_invalid_x(prob_info: dict, assignment: Assignment) -> int:
    """Return an x value that is clearly outside the target bay boundary."""
    bay_data = prob_info["bays"][assignment.bay_id]
    margin = int(bay_data["width"]) + int(bay_data["height"]) + 1000
    return int(bay_data["width"]) + margin


def run_negative_boundary_test(
    prob_info: dict,
    state: SolutionState,
    assignments: dict[int, Assignment],
    sample_block_ids: list[int],
    baseline_solution: dict,
    verbose: bool,
) -> dict:
    """Run one clear boundary-violation test against both the internal engine and the official checker."""
    require(sample_block_ids, "At least one sampled block is required for the negative boundary test.")
    target_block_id = sample_block_ids[0]
    original_assignment = assignments[target_block_id]
    invalid_candidate = Assignment(
        block_id=original_assignment.block_id,
        bay_id=original_assignment.bay_id,
        orient_idx=original_assignment.orient_idx,
        x=compute_large_invalid_x(prob_info, original_assignment),
        y=original_assignment.y,
        entry_time=original_assignment.entry_time,
        exit_time=original_assignment.exit_time,
    )

    before_state_snapshot = make_state_snapshot(state)
    internal_result = evaluate_final_candidate_feasibility(prob_info, state, invalid_candidate)
    if make_state_snapshot(state) != before_state_snapshot:
        raise AssertionError("State changed during the internal negative boundary test.")

    original_solution_snapshot = make_solution_snapshot(baseline_solution)
    invalid_solution = deepcopy(baseline_solution)
    entry_patched = False
    for ops_at_time in invalid_solution["operations"].values():
        for op in ops_at_time:
            if op["type"] == "ENTRY" and op["block_id"] == target_block_id:
                op["x"] = invalid_candidate.x
                entry_patched = True
                break
        if entry_patched:
            break
    require(entry_patched, f"Could not find the ENTRY operation for block_id {target_block_id} in baseline solution.")

    official_result = check_feasibility(prob_info, invalid_solution)
    require(
        baseline_solution == original_solution_snapshot,
        "The original baseline solution was modified during the negative boundary test.",
    )

    if verbose:
        print(
            f"[negative-boundary] internal stage={internal_result.stage} "
            f"static_stage={internal_result.static_result.stage} reason={internal_result.reason}"
        )
        print(
            f"[negative-boundary] official feasible={official_result['feasible']} "
            f"stage={official_result['stage']}"
        )

    internal_pass = (internal_result.feasible is False) and (internal_result.stage == "STATIC_FEASIBILITY")
    official_pass = official_result["feasible"] is False

    return {
        "block_id": target_block_id,
        "invalid_candidate": invalid_candidate,
        "internal_result": internal_result,
        "official_result": official_result,
        "internal_pass": internal_pass,
        "official_pass": official_pass,
        "pass": internal_pass and official_pass,
    }


def determine_overall_result(
    official_result: dict,
    reconstruction_ok: bool,
    state_ok: bool,
    objective_ok: bool,
    reinsertion_ok: bool,
    event_time_ok: bool,
    zero_delta_ok: bool,
    negative_boundary_ok: bool,
) -> str:
    """Classify the final cross-check outcome."""
    if not official_result["feasible"]:
        return "FAIL"
    if not reconstruction_ok or not state_ok:
        return "FAIL"
    if all((objective_ok, reinsertion_ok, event_time_ok, zero_delta_ok, negative_boundary_ok)):
        return "PASS"
    return "PARTIAL"


def main() -> None:
    """Run the full baseline-backed cross-check."""
    args = parse_args()
    problem_path = Path(args.problem).expanduser().resolve()
    root_dir = Path(__file__).resolve().parents[2]
    baseline_dir = root_dir / "ogc2026" / "baseline"

    prob_info = load_problem(problem_path)
    baseline_solution, baseline_runtime = run_baseline_solution(
        prob_info=prob_info,
        timelimit=args.timelimit,
        repair_mode=args.repair_mode,
        baseline_dir=baseline_dir,
    )
    official_result = check_feasibility(prob_info, baseline_solution)

    reconstruction_ok = False
    state_ok = False
    objective_summary = None
    reinsertion_summary = None
    event_time_summary = None
    zero_delta_summary = None
    negative_boundary_summary = None
    reconstruction_stats = {
        "reconstructed_blocks": 0,
        "duplicate_entries": 0,
        "duplicate_exits": 0,
        "unknown_types": 0,
    }
    sample_block_ids: list[int] = []

    if official_result["feasible"]:
        assignments, reconstruction_stats = _parse_solution_assignments(prob_info, baseline_solution)
        reconstruction_ok = len(assignments) == len(prob_info["blocks"])

        state = build_complete_state(prob_info, assignments)
        state_ok = (
            len(state.assignments) == len(prob_info["blocks"])
            and all(state.get_assignment(block_id) == assignments[block_id] for block_id in sorted(assignments))
        )

        objective_summary = crosscheck_objective(prob_info, state, official_result, verbose=args.verbose)

        sample_block_ids = select_sample_block_ids(assignments, args.sample_blocks)
        reinsertion_summary = run_reinsertion_checks(
            prob_info=prob_info,
            state=state,
            assignments=assignments,
            sample_block_ids=sample_block_ids,
            verbose=args.verbose,
        )

        event_time_pairs = collect_event_time_pairs(assignments, sample_block_ids)
        event_time_summary = run_event_time_checks(
            prob_info=prob_info,
            state=state,
            event_time_pairs=event_time_pairs,
            verbose=args.verbose,
        )

        zero_delta_summary = run_zero_delta_checks(
            prob_info=prob_info,
            state=state,
            assignments=assignments,
            sample_block_ids=sample_block_ids,
            verbose=args.verbose,
        )

        negative_boundary_summary = run_negative_boundary_test(
            prob_info=prob_info,
            state=state,
            assignments=assignments,
            sample_block_ids=sample_block_ids,
            baseline_solution=baseline_solution,
            verbose=args.verbose,
        )

    overall_result = determine_overall_result(
        official_result=official_result,
        reconstruction_ok=reconstruction_ok,
        state_ok=state_ok,
        objective_ok=(objective_summary is not None and objective_summary["pass"]),
        reinsertion_ok=(reinsertion_summary is not None and reinsertion_summary["pass"]),
        event_time_ok=(event_time_summary is not None and event_time_summary["pass"]),
        zero_delta_ok=(zero_delta_summary is not None and zero_delta_summary["pass"]),
        negative_boundary_ok=(negative_boundary_summary is not None and negative_boundary_summary["pass"]),
    )

    print("Baseline engine crosscheck")
    print("=" * 50)
    print_kv("problem:", problem_path)
    print_kv("timelimit:", args.timelimit)
    print_kv("repair mode:", args.repair_mode)
    print_kv("baseline runtime:", format_duration(baseline_runtime))
    print_kv("official checker feasible:", "PASS" if official_result["feasible"] else "FAIL")
    print_kv("official stage:", official_result["stage"])
    print_kv("official violations:", len(official_result["violations"]))
    print_kv("official obj1:", official_result["obj1"])
    print_kv("official obj2:", official_result["obj2"])
    print_kv("official obj3:", official_result["obj3"])
    print_kv("official objective:", official_result["objective"])
    print("")

    print("assignment reconstruction:")
    print_kv("  reconstructed blocks:", f"{reconstruction_stats['reconstructed_blocks']} / {len(prob_info['blocks'])}")
    print_kv("  duplicate entries:", reconstruction_stats["duplicate_entries"])
    print_kv("  duplicate exits:", reconstruction_stats["duplicate_exits"])
    print_kv("  unknown op types:", reconstruction_stats["unknown_types"])
    print_kv("  state consistency:", "PASS" if state_ok else "FAIL")
    print("")

    print("objective crosscheck:")
    if objective_summary is None:
        print_kv("  result:", "SKIPPED")
    else:
        internal_objective = objective_summary["internal"]
        print_kv(
            "  obj1 internal / official:",
            f"{format_value(internal_objective.obj1)} / {format_value(official_result['obj1'])}",
        )
        print_kv(
            "  obj2 internal / official:",
            f"{format_value(internal_objective.obj2)} / {format_value(official_result['obj2'])}",
        )
        print_kv(
            "  obj3 internal / official:",
            f"{format_value(internal_objective.obj3)} / {format_value(official_result['obj3'])}",
        )
        print_kv(
            "  total internal / official:",
            f"{format_value(internal_objective.objective)} / {format_value(official_result['objective'])}",
        )
        print_kv("  completeness:", "PASS" if objective_summary["completeness_ok"] else "FAIL")
        print_kv("  bay load cache:", "PASS" if objective_summary["bay_loads_match"] else "FAIL")
        print_kv("  result:", "PASS" if objective_summary["pass"] else "FAIL")
    print("")

    print("candidate reinsertion:")
    if reinsertion_summary is None:
        print_kv("  result:", "SKIPPED")
    else:
        print_kv("  checked blocks:", reinsertion_summary["checked_blocks"])
        print_kv("  PASS:", reinsertion_summary["pass_count"])
        print_kv("  FAIL:", reinsertion_summary["fail_count"])
        print_kv("  state unchanged:", "PASS" if reinsertion_summary["state_unchanged"] else "FAIL")
        if reinsertion_summary["stage_counts"]:
            print_kv("  failed stages:", dict(reinsertion_summary["stage_counts"]))
        print_kv("  result:", "PASS" if reinsertion_summary["pass"] else "FAIL")
    print("")

    print("event-time order:")
    if event_time_summary is None:
        print_kv("  result:", "SKIPPED")
    else:
        print_kv("  checked event times:", event_time_summary["checked_event_times"])
        print_kv("  PASS:", event_time_summary["pass_count"])
        print_kv("  FAIL:", event_time_summary["fail_count"])
        print_kv("  state unchanged:", "PASS" if event_time_summary["state_unchanged"] else "FAIL")
        if event_time_summary["stage_counts"]:
            print_kv("  failed stages:", dict(event_time_summary["stage_counts"]))
        print_kv("  result:", "PASS" if event_time_summary["pass"] else "FAIL")
    print("")

    print("zero-delta replacement:")
    if zero_delta_summary is None:
        print_kv("  result:", "SKIPPED")
    else:
        print_kv("  checked blocks:", zero_delta_summary["checked_blocks"])
        print_kv("  zero delta PASS:", zero_delta_summary["pass_count"])
        print_kv("  zero delta FAIL:", zero_delta_summary["fail_count"])
        print_kv("  state unchanged:", "PASS" if zero_delta_summary["state_unchanged"] else "FAIL")
        print_kv("  result:", "PASS" if zero_delta_summary["pass"] else "FAIL")
    print("")

    print("negative boundary test:")
    if negative_boundary_summary is None:
        print_kv("  result:", "SKIPPED")
    else:
        print_kv("  block_id:", negative_boundary_summary["block_id"])
        print_kv("  internal engine:", "PASS" if negative_boundary_summary["internal_pass"] else "FAIL")
        print_kv("  official checker:", "PASS" if negative_boundary_summary["official_pass"] else "FAIL")
        print_kv(
            "  internal stage:",
            negative_boundary_summary["internal_result"].stage,
        )
        print_kv(
            "  internal static stage:",
            negative_boundary_summary["internal_result"].static_result.stage,
        )
        print_kv(
            "  official stage:",
            negative_boundary_summary["official_result"]["stage"],
        )
        print_kv("  result:", "PASS" if negative_boundary_summary["pass"] else "FAIL")
    print("")

    print_kv("overall result:", overall_result)


if __name__ == "__main__":
    main()
