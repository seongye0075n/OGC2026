"""Skeleton helpers for building the first complete solution."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import time
from typing import Any

try:
    from .parameters import get_default_config
except ImportError:  # pragma: no cover - used by Algorithm Tester folder import
    from parameters import get_default_config


@dataclass(frozen=True, slots=True)
class Assignment:
    """
    Complete placement information for one block.

    The time interval follows the half-open convention:
    [entry_time, exit_time)
    """

    block_id: int
    bay_id: int
    orient_idx: int
    x: int
    y: int
    entry_time: int
    exit_time: int


@dataclass(frozen=True, slots=True)
class AssignmentChange:
    """One insertion, removal, or replacement on a block assignment."""

    block_id: int
    old_assignment: Assignment | None
    new_assignment: Assignment | None

    def __post_init__(self) -> None:
        if self.old_assignment is None and self.new_assignment is None:
            raise ValueError("AssignmentChange cannot have both old_assignment and new_assignment set to None.")
        if self.old_assignment is not None and self.old_assignment.block_id != self.block_id:
            raise ValueError("old_assignment.block_id must match AssignmentChange.block_id.")
        if self.new_assignment is not None and self.new_assignment.block_id != self.block_id:
            raise ValueError("new_assignment.block_id must match AssignmentChange.block_id.")


class SolutionState:
    """
    Internal solution container for assignments and derived bay indexes.

    assignments is the single source of truth.
    bay_blocks and bay_workloads are derived indexes for fast lookup.
    """

    def __init__(self, prob_info: dict):
        if not isinstance(prob_info, dict):
            raise TypeError(f"prob_info must be a dict, got {type(prob_info).__name__}.")
        if "blocks" not in prob_info or "bays" not in prob_info:
            raise ValueError("prob_info must contain 'blocks' and 'bays'.")
        if not isinstance(prob_info["blocks"], list):
            raise TypeError("prob_info['blocks'] must be a list.")
        if not isinstance(prob_info["bays"], list):
            raise TypeError("prob_info['bays'] must be a list.")

        self.prob_info = prob_info
        self.assignments: dict[int, Assignment] = {}
        self.bay_blocks: dict[int, set[int]] = {
            bay_id: set() for bay_id in range(len(self.prob_info["bays"]))
        }
        self.bay_workloads: dict[int, int | float] = {
            bay_id: 0 for bay_id in range(len(self.prob_info["bays"]))
        }
        self._bay_assignments_cache: dict[int, tuple[Assignment, ...]] = {}
        self._bay_event_cache: dict[int, tuple[tuple[Assignment, ...], tuple[int, ...], tuple[int, ...], int]] = {}

    def get_assignment(self, block_id):
        """Return the current assignment for block_id, or None if it is not assigned."""
        self._validate_block_id(block_id)
        return self.assignments.get(block_id)

    def get_blocks_in_bay(self, bay_id):
        """Return an immutable snapshot of block_ids currently assigned to one bay."""
        self._validate_bay_id(bay_id)
        return frozenset(self.bay_blocks[bay_id])

    def get_bay_assignments_snapshot(self, bay_id: int) -> tuple[Assignment, ...]:
        """Return one deterministic cached assignment snapshot for a bay."""
        self._validate_bay_id(bay_id)
        cached = self._bay_assignments_cache.get(bay_id)
        if cached is None:
            cached = tuple(self.assignments[block_id] for block_id in sorted(self.bay_blocks[bay_id]))
            self._bay_assignments_cache[bay_id] = cached
        return cached

    def get_bay_event_summary(
        self,
        bay_id: int,
    ) -> tuple[tuple[Assignment, ...], tuple[int, ...], tuple[int, ...], int]:
        """Return cached assignments, entry events, exit events, and latest exit for one bay."""
        self._validate_bay_id(bay_id)
        cached = self._bay_event_cache.get(bay_id)
        if cached is None:
            assignments = self.get_bay_assignments_snapshot(bay_id)
            entry_events = tuple(assignment.entry_time for assignment in assignments)
            exit_events = tuple(assignment.exit_time for assignment in assignments)
            latest_exit = max(exit_events, default=0)
            cached = (assignments, entry_events, exit_events, latest_exit)
            self._bay_event_cache[bay_id] = cached
        return cached

    def add_assignment(self, assignment):
        """
        Add a new assignment and update all derived indexes.

        Raises ValueError if the block is already assigned.
        """
        self._validate_assignment(assignment)
        if assignment.block_id in self.assignments:
            raise ValueError(f"block_id {assignment.block_id} is already assigned.")

        workload = self._get_block_workload(assignment.block_id)
        self.assignments[assignment.block_id] = assignment
        self.bay_blocks[assignment.bay_id].add(assignment.block_id)
        self.bay_workloads[assignment.bay_id] += workload
        self._invalidate_bay_cache(assignment.bay_id)
        return assignment

    def remove_assignment(self, block_id):
        """Remove one assignment and return the removed Assignment."""
        self._validate_block_id(block_id)
        if block_id not in self.assignments:
            raise KeyError(f"block_id {block_id} is not assigned.")

        assignment = self.assignments.pop(block_id)
        workload = self._get_block_workload(block_id)
        self.bay_blocks[assignment.bay_id].remove(block_id)
        self.bay_workloads[assignment.bay_id] -= workload
        self._invalidate_bay_cache(assignment.bay_id)
        return assignment

    def replace_assignment(self, block_id, new_assignment):
        """
        Replace the current assignment for block_id and return the previous one.

        The update is validated before any mutation so the state cannot be left
        half-updated by an invalid replacement request.
        """
        self._validate_block_id(block_id)
        if block_id not in self.assignments:
            raise KeyError(f"block_id {block_id} is not assigned.")
        self._validate_assignment(new_assignment)
        if new_assignment.block_id != block_id:
            raise ValueError("new_assignment.block_id must match the requested block_id.")

        old_assignment = self.assignments[block_id]
        if old_assignment.bay_id != new_assignment.bay_id:
            workload = self._get_block_workload(block_id)
            self.bay_blocks[old_assignment.bay_id].remove(block_id)
            self.bay_workloads[old_assignment.bay_id] -= workload
            self.bay_blocks[new_assignment.bay_id].add(block_id)
            self.bay_workloads[new_assignment.bay_id] += workload
            self._invalidate_bay_cache(old_assignment.bay_id)
            self._invalidate_bay_cache(new_assignment.bay_id)
        else:
            self._invalidate_bay_cache(old_assignment.bay_id)

        self.assignments[block_id] = new_assignment
        return old_assignment

    def get_time_overlapping_blocks(
        self,
        bay_id,
        entry_time,
        exit_time,
        exclude_block_id=None,
    ):
        """
        Return sorted block_ids in one bay whose time intervals overlap.

        Overlap rule:
        candidate_entry < existing_exit and existing_entry < candidate_exit
        """
        self._validate_bay_id(bay_id)
        self._validate_int("entry_time", entry_time)
        self._validate_int("exit_time", exit_time)
        if entry_time >= exit_time:
            raise ValueError("entry_time must be smaller than exit_time.")
        if exclude_block_id is not None:
            self._validate_block_id(exclude_block_id)

        overlaps: list[int] = []
        for assignment in self.get_bay_assignments_snapshot(bay_id):
            if exclude_block_id is not None and assignment.block_id == exclude_block_id:
                continue
            if entry_time < assignment.exit_time and assignment.entry_time < exit_time:
                overlaps.append(assignment.block_id)

        return sorted(overlaps)

    def apply_change(self, change):
        """Apply one assignment insertion, removal, or replacement."""
        self._validate_change(change)

        if change.old_assignment is None:
            if self.assignments.get(change.block_id) is not None:
                raise ValueError(f"Cannot insert block_id {change.block_id}: it is already assigned.")
            return self.add_assignment(change.new_assignment)

        current_assignment = self.assignments.get(change.block_id)
        if current_assignment is None:
            raise KeyError(f"block_id {change.block_id} is not assigned.")
        if current_assignment != change.old_assignment:
            raise ValueError(
                f"Current assignment for block_id {change.block_id} does not match change.old_assignment."
            )

        if change.new_assignment is None:
            return self.remove_assignment(change.block_id)

        self.replace_assignment(change.block_id, change.new_assignment)
        return change.new_assignment

    def undo_change(self, change):
        """Undo one previously applied AssignmentChange."""
        self._validate_change(change)

        if change.old_assignment is None:
            current_assignment = self.assignments.get(change.block_id)
            if current_assignment is None:
                raise KeyError(f"block_id {change.block_id} is not assigned.")
            if current_assignment != change.new_assignment:
                raise ValueError(
                    f"Current assignment for block_id {change.block_id} does not match change.new_assignment."
                )
            return self.remove_assignment(change.block_id)

        if change.new_assignment is None:
            if self.assignments.get(change.block_id) is not None:
                raise ValueError(f"Cannot restore block_id {change.block_id}: it is already assigned.")
            return self.add_assignment(change.old_assignment)

        current_assignment = self.assignments.get(change.block_id)
        if current_assignment is None:
            raise KeyError(f"block_id {change.block_id} is not assigned.")
        if current_assignment != change.new_assignment:
            raise ValueError(
                f"Current assignment for block_id {change.block_id} does not match change.new_assignment."
            )
        self.replace_assignment(change.block_id, change.old_assignment)
        return change.old_assignment

    def validate_internal_state(self):
        """Validate assignment indexes and basic field consistency."""
        expected_bay_ids = set(range(len(self.prob_info["bays"])))
        if set(self.bay_blocks) != expected_bay_ids:
            raise AssertionError("bay_blocks keys do not match the bay ids in prob_info.")
        if set(self.bay_workloads) != expected_bay_ids:
            raise AssertionError("bay_workloads keys do not match the bay ids in prob_info.")

        for block_id, assignment in self.assignments.items():
            if block_id != assignment.block_id:
                raise AssertionError(
                    f"Assignment key {block_id} does not match Assignment.block_id {assignment.block_id}."
                )
            self._validate_assignment(assignment)
            if assignment.block_id not in self.bay_blocks[assignment.bay_id]:
                raise AssertionError(
                    f"block_id {assignment.block_id} is missing from bay_blocks[{assignment.bay_id}]."
                )

        seen_block_ids: set[int] = set()
        for bay_id, block_ids in self.bay_blocks.items():
            for block_id in block_ids:
                if block_id in seen_block_ids:
                    raise AssertionError(f"block_id {block_id} appears in more than one bay_blocks entry.")
                seen_block_ids.add(block_id)
                if block_id not in self.assignments:
                    raise AssertionError(f"block_id {block_id} exists in bay_blocks but not in assignments.")
                assignment = self.assignments[block_id]
                if assignment.bay_id != bay_id:
                    raise AssertionError(
                        f"block_id {block_id} is in bay_blocks[{bay_id}] but assignment says bay_id {assignment.bay_id}."
                    )

        if seen_block_ids != set(self.assignments):
            raise AssertionError("assignments and bay_blocks do not refer to the same set of block_ids.")

        recomputed_workloads: dict[int, int | float] = {bay_id: 0 for bay_id in expected_bay_ids}
        for assignment in self.assignments.values():
            recomputed_workloads[assignment.bay_id] += self._get_block_workload(assignment.block_id)
        if recomputed_workloads != self.bay_workloads:
            raise AssertionError(
                f"bay_workloads mismatch: expected {recomputed_workloads}, found {self.bay_workloads}."
            )

        return True

    def _validate_change(self, change) -> None:
        """Validate the basic structure of one AssignmentChange."""
        if not isinstance(change, AssignmentChange):
            raise TypeError(f"change must be an AssignmentChange, got {type(change).__name__}.")

    def _invalidate_bay_cache(self, bay_id: int) -> None:
        """Drop cached deterministic bay snapshots after any bay mutation."""
        self._bay_assignments_cache.pop(bay_id, None)
        self._bay_event_cache.pop(bay_id, None)

    def _validate_assignment(self, assignment) -> None:
        """Validate basic Assignment field ranges and types."""
        if not isinstance(assignment, Assignment):
            raise TypeError(f"assignment must be an Assignment, got {type(assignment).__name__}.")

        self._validate_block_id(assignment.block_id)
        self._validate_bay_id(assignment.bay_id)
        self._validate_int("orient_idx", assignment.orient_idx)
        self._validate_int("x", assignment.x)
        self._validate_int("y", assignment.y)
        self._validate_int("entry_time", assignment.entry_time)
        self._validate_int("exit_time", assignment.exit_time)

        num_orientations = self._get_num_orientations(assignment.block_id)
        if not 0 <= assignment.orient_idx < num_orientations:
            raise ValueError(
                f"orient_idx {assignment.orient_idx} is out of range for block_id {assignment.block_id}."
            )
        if assignment.entry_time >= assignment.exit_time:
            raise ValueError(
                f"entry_time must be smaller than exit_time for block_id {assignment.block_id}."
            )

    def _validate_block_id(self, block_id) -> None:
        """Validate that block_id is an integer index into prob_info['blocks']."""
        self._validate_int("block_id", block_id)
        if not 0 <= block_id < len(self.prob_info["blocks"]):
            raise ValueError(f"block_id {block_id} is out of range.")

    def _validate_bay_id(self, bay_id) -> None:
        """Validate that bay_id is an integer index into prob_info['bays']."""
        self._validate_int("bay_id", bay_id)
        if not 0 <= bay_id < len(self.prob_info["bays"]):
            raise ValueError(f"bay_id {bay_id} is out of range.")

    @staticmethod
    def _validate_int(name: str, value) -> None:
        """Validate that a field is a plain integer."""
        if type(value) is not int:
            raise TypeError(f"{name} must be an int, got {type(value).__name__}.")

    def _get_num_orientations(self, block_id: int) -> int:
        """Return the number of available orientations for one block."""
        block_data = self.prob_info["blocks"][block_id]
        shape = block_data.get("shape")
        if not isinstance(shape, list):
            raise ValueError(f"prob_info['blocks'][{block_id}]['shape'] must be a list.")
        return len(shape)

    def _get_block_workload(self, block_id: int) -> int | float:
        """Return the workload value stored for one block."""
        block_data = self.prob_info["blocks"][block_id]
        if "workload" not in block_data:
            raise ValueError(f"prob_info['blocks'][{block_id}] is missing 'workload'.")
        return block_data["workload"]


def _validate_prob_info_for_candidates(prob_info: dict) -> None:
    """Validate the minimum prob_info fields needed for candidate generation."""
    if not isinstance(prob_info, dict):
        raise TypeError(f"prob_info must be a dict, got {type(prob_info).__name__}.")
    if "blocks" not in prob_info or "bays" not in prob_info:
        raise ValueError("prob_info must contain 'blocks' and 'bays'.")
    if not isinstance(prob_info["blocks"], list):
        raise TypeError("prob_info['blocks'] must be a list.")
    if not isinstance(prob_info["bays"], list):
        raise TypeError("prob_info['bays'] must be a list.")


def _coerce_solution_state(prob_info: dict, partial_assignments) -> SolutionState:
    """Convert partial_assignments into a SolutionState without deep-copying the whole state."""
    if partial_assignments is None:
        return SolutionState(prob_info)

    if isinstance(partial_assignments, SolutionState):
        _validate_prob_info_compatibility(prob_info, partial_assignments.prob_info)
        return partial_assignments

    state = SolutionState(prob_info)
    for assignment in partial_assignments:
        state.add_assignment(assignment)
    return state


def _validate_prob_info_compatibility(prob_info: dict, other_prob_info: dict) -> None:
    """Validate that two prob_info objects describe the same index ranges."""
    _validate_prob_info_for_candidates(other_prob_info)
    if len(prob_info["blocks"]) != len(other_prob_info["blocks"]):
        raise ValueError("partial_assignments SolutionState has a different number of blocks.")
    if len(prob_info["bays"]) != len(other_prob_info["bays"]):
        raise ValueError("partial_assignments SolutionState has a different number of bays.")


def _get_block_data(prob_info: dict, block_id: int) -> dict:
    """Return the raw block data after validating block_id."""
    if type(block_id) is not int:
        raise TypeError(f"block_id must be an int, got {type(block_id).__name__}.")
    if not 0 <= block_id < len(prob_info["blocks"]):
        raise ValueError(f"block_id {block_id} is out of range.")
    return prob_info["blocks"][block_id]


def _get_num_orientations(block_data: dict, block_id: int) -> int:
    """Return the number of orientations declared for one block."""
    shape = block_data.get("shape")
    if not isinstance(shape, list):
        raise ValueError(f"prob_info['blocks'][{block_id}]['shape'] must be a list.")
    return len(shape)


def _get_bay_dimensions(prob_info: dict, bay_id: int) -> tuple[int | float, int | float]:
    """Return (width, height) for one bay."""
    if not 0 <= bay_id < len(prob_info["bays"]):
        raise ValueError(f"bay_id {bay_id} is out of range.")
    bay_data = prob_info["bays"][bay_id]
    if "width" not in bay_data or "height" not in bay_data:
        raise ValueError(f"prob_info['bays'][{bay_id}] must contain 'width' and 'height'.")
    return bay_data["width"], bay_data["height"]


def _compute_local_bbox(block_data: dict, orient_idx: int, block_id: int) -> tuple[float, float, float, float]:
    """Compute the local bounding box of one orientation using all layer vertices."""
    shape = block_data["shape"]
    if not 0 <= orient_idx < len(shape):
        raise ValueError(f"orient_idx {orient_idx} is out of range for block_id {block_id}.")

    verts = [vert for layer in shape[orient_idx]["layers"] for vert in layer]
    if not verts:
        raise ValueError(f"block_id {block_id}, orient_idx {orient_idx} has no vertices.")

    xs = [float(vert[0]) for vert in verts]
    ys = [float(vert[1]) for vert in verts]
    return min(xs), min(ys), max(xs), max(ys)


def _get_orientation_bbox_cache(prob_info: dict, block_id: int) -> dict[int, tuple[float, float, float, float]]:
    """Build one-call cache of local bounding boxes for all orientations of one block."""
    block_data = _get_block_data(prob_info, block_id)
    return {
        orient_idx: _compute_local_bbox(block_data, orient_idx, block_id)
        for orient_idx in range(_get_num_orientations(block_data, block_id))
    }


def _bbox_can_fit_in_bay(
    local_bbox: tuple[float, float, float, float],
    bay_width,
    bay_height,
) -> bool:
    """Return True if some reference point could place this bounding box inside the bay."""
    min_x, min_y, max_x, max_y = local_bbox
    return (max_x - min_x) <= bay_width and (max_y - min_y) <= bay_height


def _is_bbox_inside_bay(
    x: int,
    y: int,
    local_bbox: tuple[float, float, float, float],
    bay_width,
    bay_height,
) -> bool:
    """Return True if the translated bounding box stays fully inside the bay."""
    min_x, min_y, max_x, max_y = local_bbox
    return (
        0 <= x + min_x
        and x + max_x <= bay_width
        and 0 <= y + min_y
        and y + max_y <= bay_height
    )


def _get_world_bbox(
    assignment: Assignment,
    bbox_cache: dict[tuple[int, int], tuple[float, float, float, float]],
    prob_info: dict,
) -> tuple[float, float, float, float]:
    """Return the world-coordinate bounding box for one placed assignment."""
    key = (assignment.block_id, assignment.orient_idx)
    if key not in bbox_cache:
        block_data = _get_block_data(prob_info, assignment.block_id)
        bbox_cache[key] = _compute_local_bbox(block_data, assignment.orient_idx, assignment.block_id)
    min_x, min_y, max_x, max_y = bbox_cache[key]
    return (
        assignment.x + min_x,
        assignment.y + min_y,
        assignment.x + max_x,
        assignment.y + max_y,
    )


def _generate_reference_positions(
    state: SolutionState,
    prob_info: dict,
    block_id: int,
    bay_id: int,
    local_bbox: tuple[float, float, float, float],
    bbox_cache: dict[tuple[int, int], tuple[float, float, float, float]],
    max_positions: int | None,
) -> list[tuple[int, int]]:
    """
    Generate deterministic bottom-left oriented reference-point candidates.

    Positions are built from one base anchor and contact anchors derived from
    existing block bounding boxes in the same bay.
    """
    bay_width, bay_height = _get_bay_dimensions(prob_info, bay_id)
    min_x, min_y, _, _ = local_bbox

    x_candidates = {int(math.ceil(-min_x))}
    y_candidates = {int(math.ceil(-min_y))}

    for existing_assignment in state.get_bay_assignments_snapshot(bay_id):
        if existing_assignment.block_id == block_id:
            continue
        _, _, existing_max_x, existing_max_y = _get_world_bbox(existing_assignment, bbox_cache, prob_info)
        x_candidates.add(int(math.ceil(existing_max_x - min_x)))
        y_candidates.add(int(math.ceil(existing_max_y - min_y)))

    positions = [
        (candidate_x, candidate_y)
        for candidate_y in sorted(y_candidates)
        for candidate_x in sorted(x_candidates)
        if _is_bbox_inside_bay(candidate_x, candidate_y, local_bbox, bay_width, bay_height)
    ]

    if max_positions is not None:
        positions = positions[:max_positions]
    return positions


def _generate_entry_times(
    state: SolutionState,
    prob_info: dict,
    block_id: int,
    bay_id: int,
) -> list[int]:
    """Generate deterministic entry times from release_time and same-bay exit times."""
    block_data = _get_block_data(prob_info, block_id)
    release_time = block_data.get("release_time")
    if type(release_time) is not int:
        raise TypeError(f"release_time for block_id {block_id} must be an int.")

    candidate_times = {release_time}
    for existing_assignment in state.get_bay_assignments_snapshot(bay_id):
        if existing_assignment.block_id == block_id:
            continue
        if existing_assignment.exit_time >= release_time:
            candidate_times.add(existing_assignment.exit_time)

    return sorted(candidate_times)


def _resolve_max_candidate_positions(config: dict | None) -> int | None:
    """Read max_candidate_positions from config with basic type validation."""
    merged_config = get_default_config(config)
    max_positions = merged_config.get("max_candidate_positions")
    if max_positions is None:
        return None
    if type(max_positions) is not int:
        raise TypeError("config['max_candidate_positions'] must be an int or None.")
    if max_positions <= 0:
        return 0
    return max_positions


def _candidate_sort_key(assignment: Assignment) -> tuple[int, int, int, int, int]:
    """Deterministic ordering for generated candidates."""
    return (
        assignment.entry_time,
        assignment.bay_id,
        assignment.orient_idx,
        assignment.y,
        assignment.x,
    )


def create_initial_solution(prob_info, deadline, config=None):
    """
    새로운 초기해를 생성한다.

    아직 세부 알고리즘은 구현하지 않았으며,
    앞으로 블록 순서 및 배치 방법을 이 함수에서 작성한다.

    Parameters
    ----------
    prob_info : dict
        Problem instance loaded from the official JSON file.
    deadline : float
        Absolute wall-clock deadline for initial construction.
    config : dict | None
        Optional parameter overrides for this run.

    Returns
    -------
    dict
        Future internal initial-solution representation.
    """
    _ = prob_info
    _ = deadline
    _ = get_default_config(config)

    # TODO: decide the block processing order.
    # TODO: generate placement candidates for each block.
    # TODO: compare candidates using a user-defined rule.
    # TODO: build a complete assignment record for every block.
    raise NotImplementedError(
        "Initial solution construction is not implemented yet. "
        "Implement block ordering, candidate generation, and placement logic in "
        "submission/initial_solution.py."
    )


def make_block_order(prob_info, config=None):
    """
    Build the order in which blocks will be placed.

    Parameters
    ----------
    prob_info : dict
        Problem instance data.
    config : dict | None
        Configuration that may later control ordering rules.
    """
    _ = prob_info
    _ = config
    raise NotImplementedError("TODO: define the block ordering rule.")


def generate_candidate_placements(prob_info, block_id, partial_assignments, config=None):
    """
    Generate deterministic pre-feasibility Assignment candidates for one block.

    Parameters
    ----------
    prob_info : dict
        Problem instance data.
    block_id : int
        Index of the block currently under consideration.
    partial_assignments : list | SolutionState | None
        Existing placements used to derive bay contact points and entry times.
    config : dict | None
        Configuration that may later control candidate generation.

    Returns
    -------
    list[Assignment]
        Candidate assignments sorted deterministically.
    """
    _validate_prob_info_for_candidates(prob_info)
    state = _coerce_solution_state(prob_info, partial_assignments)
    state._validate_block_id(block_id)

    block_data = _get_block_data(prob_info, block_id)
    processing_time = block_data.get("processing_time")
    if type(processing_time) is not int:
        raise TypeError(f"processing_time for block_id {block_id} must be an int.")
    if processing_time <= 0:
        raise ValueError(f"processing_time for block_id {block_id} must be positive.")

    current_assignment = state.get_assignment(block_id)
    max_positions = _resolve_max_candidate_positions(config)
    target_bbox_cache = _get_orientation_bbox_cache(prob_info, block_id)
    shared_bbox_cache: dict[tuple[int, int], tuple[float, float, float, float]] = {
        (block_id, orient_idx): bbox for orient_idx, bbox in target_bbox_cache.items()
    }

    candidate_set: set[Assignment] = set()

    for bay_id in range(len(prob_info["bays"])):
        bay_width, bay_height = _get_bay_dimensions(prob_info, bay_id)
        entry_times = _generate_entry_times(state, prob_info, block_id, bay_id)

        for orient_idx, local_bbox in target_bbox_cache.items():
            if not _bbox_can_fit_in_bay(local_bbox, bay_width, bay_height):
                continue

            positions = _generate_reference_positions(
                state=state,
                prob_info=prob_info,
                block_id=block_id,
                bay_id=bay_id,
                local_bbox=local_bbox,
                bbox_cache=shared_bbox_cache,
                max_positions=max_positions,
            )

            for x, y in positions:
                if not _is_bbox_inside_bay(x, y, local_bbox, bay_width, bay_height):
                    continue

                for entry_time in entry_times:
                    exit_time = entry_time + processing_time
                    assignment = Assignment(
                        block_id=block_id,
                        bay_id=bay_id,
                        orient_idx=orient_idx,
                        x=int(x),
                        y=int(y),
                        entry_time=int(entry_time),
                        exit_time=int(exit_time),
                    )

                    if current_assignment is not None and assignment == current_assignment:
                        continue
                    if not _is_bbox_inside_bay(assignment.x, assignment.y, local_bbox, bay_width, bay_height):
                        continue
                    candidate_set.add(assignment)

    return sorted(candidate_set, key=_candidate_sort_key)


def select_best_candidate(block_id, candidates, partial_assignments, prob_info, config=None):
    """
    Choose one candidate placement from the generated candidates.

    Parameters
    ----------
    block_id : int
        Index of the block being placed.
    candidates : list
        Candidate placements to compare.
    partial_assignments : list
        Placements already fixed before choosing this candidate.
    prob_info : dict
        Problem instance data.
    config : dict | None
        Configuration that may later control selection rules.
    """
    _ = block_id
    _ = candidates
    _ = partial_assignments
    _ = prob_info
    _ = config
    raise NotImplementedError("TODO: define how one candidate is selected.")


def place_block(block_id, candidate, partial_assignments):
    """
    Apply one selected candidate to the partial solution state.

    Parameters
    ----------
    block_id : int
        Index of the block being placed.
    candidate : dict
        One placement choice chosen by the selection rule.
    partial_assignments : list
        Mutable list of already placed blocks.
    """
    _ = block_id
    _ = candidate
    _ = partial_assignments
    raise NotImplementedError("TODO: define how a selected candidate updates the partial solution.")


def build_initial_assignments(prob_info, block_order, deadline, config=None):
    """
    Construct assignment records for all blocks in the chosen order.

    Parameters
    ----------
    prob_info : dict
        Problem instance data.
    block_order : list
        Sequence of block indices to place.
    deadline : float
        Absolute wall-clock deadline for initial construction.
    config : dict | None
        Optional parameter overrides for this run.
    """
    _ = prob_info
    _ = block_order
    _ = deadline
    _ = config
    raise NotImplementedError("TODO: build a complete initial assignment set for every block.")


@dataclass(frozen=True, slots=True)
class PlacementRecord:
    """Diagnostic record for one selected placement during initial construction."""

    block_id: int
    order_index: int
    due_date: int
    processing_time: int
    release_time: int
    selected_bay_id: int
    selected_bay_preference: int | float
    selected_orient_idx: int
    selected_x: int
    selected_y: int
    entry_time: int
    exit_time: int
    tardiness: float
    position_source: str
    objective_delta: Any | None
    tested_bays: int
    tested_time_candidates: int
    tested_position_candidates: int
    feasibility_calls: int
    selected_entry_index: int | None = None
    selected_entry_original_rank: int | None = None
    first_success_cp_rank: int | None = None
    first_success_ep_rank: int | None = None
    cp_budget_hits: int = 0
    ep_budget_hits: int = 0
    cp_candidates_skipped: int = 0
    ep_candidates_skipped: int = 0
    early_entry_limit: int | None = None
    bays_early_tested: int = 0
    early_entries_tested: int = 0
    early_phase_calls: int = 0
    entered_tail_phase: bool = False
    tail_bays_tested: int = 0
    tail_entries_tested: int = 0
    tail_phase_calls: int = 0
    selected_phase: str = "NONE"
    selected_by_tail_jump: bool = False
    selected_bay_preference_rank: int | None = None
    middle_entries_skipped: int = 0
    tail_tardiness: float | None = None
    tail_fallback_used: bool = False
    regular_search_failed_before_tail: bool = False
    feasibility_calls_saved_estimate: int = 0
    elapsed_seconds: float = 0.0
    selected_level: str = "NONE"
    selection_reason: str | None = None
    level2_first_entry_before_sort: int | None = None
    level2_first_entry_after_sort: int | None = None
    level2_selected_entry_overlap_count: int | None = None
    level2_entry_sort_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class EntryAttemptRecord:
    """One ENTRY-time attempt inside one bay search."""

    bay_id: int
    entry_index: int
    total_entry_candidates: int
    entry_time: int
    exit_time: int
    is_tail_fallback: bool
    cp_tested_count: int
    ep_tested_count: int
    cp_budget_hit: bool
    ep_budget_hit: bool
    cp_candidates_skipped: int
    ep_candidates_skipped: int
    success_source: str | None
    first_success_cp_rank: int | None
    first_success_ep_rank: int | None
    fully_exhausted: bool
    timed_out: bool


@dataclass(frozen=True, slots=True)
class BlockDiagnosticRecord:
    """Per-block search diagnostic, including failed or timed-out attempts."""

    block_id: int
    order_index: int
    due_date: int
    processing_time: int
    release_time: int
    success: bool
    failure_reason: str | None
    selected_bay_id: int | None
    selected_bay_preference: int | float | None
    selected_orient_idx: int | None
    selected_x: int | None
    selected_y: int | None
    entry_time: int | None
    exit_time: int | None
    selected_entry_index: int | None
    selected_entry_original_rank: int | None
    selected_entry_candidates: int | None
    first_success_cp_rank: int | None
    first_success_ep_rank: int | None
    tardiness: float | None
    position_source: str | None
    early_entry_limit: int | None
    bays_early_tested: int
    early_entries_tested: int
    early_phase_calls: int
    entered_tail_phase: bool
    tail_bays_tested: int
    tail_entries_tested: int
    tail_phase_calls: int
    selected_phase: str
    selected_by_tail_jump: bool
    selected_bay_preference_rank: int | None
    middle_entries_skipped: int
    tail_tardiness: float | None
    tail_fallback_used: bool
    regular_search_failed_before_tail: bool
    tested_bays: int
    entry_candidates_generated: int
    entry_candidates_tested: int
    orientation_candidates_tested: int
    corner_points_generated: int
    corner_points_tested: int
    extreme_points_generated: int
    extreme_points_tested: int
    tested_position_candidates: int
    feasibility_calls: int
    cp_budget_hits: int
    ep_budget_hits: int
    cp_candidates_skipped: int
    ep_candidates_skipped: int
    feasibility_calls_saved_estimate: int
    failure_stage_counts: dict[str, int]
    failure_reason_counts: dict[str, int]
    entry_attempts: tuple[EntryAttemptRecord, ...]
    elapsed_seconds: float
    selected_level: str = "NONE"
    selection_reason: str | None = None
    level2_first_entry_before_sort: int | None = None
    level2_first_entry_after_sort: int | None = None
    level2_selected_entry_overlap_count: int | None = None
    level2_entry_sort_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class InitialConstructionResult:
    """Result container for the first complete initial-construction heuristic."""

    success: bool
    state: SolutionState
    failed_block_id: int | None
    placed_block_count: int
    total_block_count: int
    runtime_seconds: float
    timed_out: bool
    failure_reason: str | None
    block_order: tuple[int, ...]
    placement_records: tuple[PlacementRecord, ...]
    block_diagnostics: tuple[BlockDiagnosticRecord, ...]
    statistics: dict[str, Any]
    objective_value: Any | None


@dataclass(frozen=True, slots=True)
class _EntryGeometryContext:
    """Reusable same-entry geometry context shared by CP and EP generation."""

    overlapping_assignments: tuple[Assignment, ...]
    obstacle_bboxes: tuple[tuple[Assignment, tuple[float, float, float, float]], ...]


@dataclass(frozen=True, slots=True)
class _BaySearchResult:
    """Detailed search result for one block in one target bay."""

    assignment: Assignment | None
    position_source: str | None
    entry_candidates_generated: int
    entry_candidates_tested: int
    orientation_candidates_tested: int
    corner_points_generated: int
    corner_points_tested: int
    extreme_points_generated: int
    extreme_points_tested: int
    tested_position_candidates: int
    feasibility_calls: int
    cp_budget_hits: int
    ep_budget_hits: int
    cp_candidates_skipped: int
    ep_candidates_skipped: int
    failure_stage_counts: dict[str, int]
    failure_reason_counts: dict[str, int]
    selected_entry_index: int | None
    selected_entry_time: int | None
    first_success_cp_rank: int | None
    first_success_ep_rank: int | None
    selected_phase: str
    early_phase_entries_tested: int
    early_phase_feasibility_calls: int
    tail_phase_entries_tested: int
    tail_phase_feasibility_calls: int
    tail_fallback_used: bool
    regular_search_failed_before_tail: bool
    entry_attempts: tuple[EntryAttemptRecord, ...]
    timed_out: bool


@dataclass(frozen=True, slots=True)
class _PlacementSearchResult:
    """One block-placement search result used by the coarse completion experiment."""

    assignment: Assignment | None
    position_source: str | None
    selected_level: str
    selection_reason: str | None
    objective_delta: Any | None
    selected_entry_index: int | None
    selected_entry_candidates: int | None
    first_success_cp_rank: int | None
    first_success_ep_rank: int | None
    used_tail_entry: bool
    timed_out: bool
    tested_bays: int
    entry_candidates_generated: int
    entry_candidates_tested: int
    orientation_candidates_tested: int
    corner_points_generated: int
    corner_points_tested: int
    extreme_points_generated: int
    extreme_points_tested: int
    tested_position_candidates: int
    feasibility_calls: int
    cp_budget_hits: int
    ep_budget_hits: int
    cp_candidates_skipped: int
    ep_candidates_skipped: int
    failure_stage_counts: dict[str, int]
    failure_reason_counts: dict[str, int]
    entry_attempts: tuple[EntryAttemptRecord, ...]
    selected_entry_original_rank: int | None = None
    level2_first_entry_before_sort: int | None = None
    level2_first_entry_after_sort: int | None = None
    level2_selected_entry_overlap_count: int | None = None
    level2_entry_sort_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class _CompletionEntryOrdering:
    """Level 2 entry ordering metadata for one bay."""

    ordered_entries: tuple[int, ...]
    original_entries: tuple[int, ...]
    overlap_counts: tuple[tuple[int, int], ...]
    overlap_sort_seconds: float


def _load_construction_dependencies():
    """Import construction-time helpers lazily to avoid circular imports."""
    try:
        from .collision import evaluate_final_candidate_feasibility
        from .objective import compute_objective_delta, compute_objective_value
    except ImportError:  # pragma: no cover - direct script execution
        from collision import evaluate_final_candidate_feasibility
        from objective import compute_objective_delta, compute_objective_value
    return evaluate_final_candidate_feasibility, compute_objective_delta, compute_objective_value


def _make_initial_statistics(
    *,
    max_cp_tests_per_entry: int | None,
    max_ep_tests_per_entry: int | None,
    early_entry_limit: int | None = None,
) -> dict[str, Any]:
    """Create a mutable statistics dictionary for one construction run."""
    return {
        "blocks_attempted": 0,
        "blocks_placed": 0,
        "bays_tested": 0,
        "entry_candidates_generated": 0,
        "entry_candidates_tested": 0,
        "orientation_candidates_tested": 0,
        "corner_points_generated": 0,
        "corner_points_tested": 0,
        "extreme_points_generated": 0,
        "extreme_points_tested": 0,
        "tested_position_candidates": 0,
        "final_feasibility_calls": 0,
        "feasibility_passes": 0,
        "feasibility_failures": 0,
        "failure_stage_counts": Counter(),
        "failure_reason_counts": Counter(),
        "tardy_block_count": 0,
        "total_tardiness": 0.0,
        "selected_cp_count": 0,
        "selected_ep_count": 0,
        "maximum_entry_time": 0,
        "maximum_exit_time": 0,
        "cp_budget_limit": max_cp_tests_per_entry,
        "ep_budget_limit": max_ep_tests_per_entry,
        "early_entry_limit": early_entry_limit,
        "cp_budget_hits": 0,
        "ep_budget_hits": 0,
        "cp_candidates_skipped_by_budget": 0,
        "ep_candidates_skipped_by_budget": 0,
        "entries_cp_budget_exhausted": 0,
        "entries_ep_budget_exhausted": 0,
        "blocks_with_cp_budget_hit": 0,
        "blocks_with_ep_budget_hit": 0,
        "tail_fallback_attempts": 0,
        "tail_fallback_successes": 0,
        "tail_fallback_failures": 0,
        "blocks_selected_by_tail_fallback": 0,
        "tail_fallback_tardiness": 0.0,
        "early_phase_entries_tested": 0,
        "early_phase_feasibility_calls": 0,
        "blocks_selected_in_early_phase": 0,
        "blocks_entering_tail_phase": 0,
        "tail_phase_bays_tested": 0,
        "tail_entries_tested": 0,
        "tail_phase_feasibility_calls": 0,
        "blocks_selected_by_tail_jump": 0,
        "blocks_failed_after_tail_phase": 0,
        "middle_entries_skipped": 0,
        "estimated_calls_avoided_by_middle_skip": 0,
        "duplicate_tail_entries_skipped": 0,
        "estimated_saved_feasibility_calls": 0,
        "blocks_selected_in_level1": 0,
        "blocks_selected_in_level2": 0,
        "blocks_selected_with_tail_entry": 0,
        "completion_mode_trigger_no_feasible": 0,
        "completion_mode_trigger_block_budget": 0,
        "completion_mode_trigger_remaining_time": 0,
        "level2_entry_candidates_total": 0,
        "level2_entry_sort_seconds": 0.0,
    }


def _finalize_counter(counter: Counter[str]) -> dict[str, int]:
    """Convert a counter to a deterministic plain dictionary."""
    return {key: counter[key] for key in sorted(counter)}


def _finalize_statistics(statistics: dict[str, Any]) -> dict[str, Any]:
    """Convert internal counters to plain serializable structures."""
    return {
        key: _finalize_counter(value) if isinstance(value, Counter) else value
        for key, value in statistics.items()
    }


def _check_deadline(deadline: float | None) -> bool:
    """Return True when the current wall clock has reached the deadline."""
    return deadline is not None and time.perf_counter() >= deadline


def _strict_interval_overlap(a_min: float, a_max: float, b_min: float, b_max: float) -> bool:
    """Return True if two open intervals overlap under the official strict rule."""
    return a_min < b_max and b_min < a_max


def _get_processing_time(block_data: dict, block_id: int) -> int:
    """Return one block processing time after validating its type."""
    processing_time = block_data.get("processing_time")
    if type(processing_time) is not int:
        raise TypeError(f"processing_time for block_id {block_id} must be an int.")
    if processing_time <= 0:
        raise ValueError(f"processing_time for block_id {block_id} must be positive.")
    return processing_time


def _get_release_time(block_data: dict, block_id: int) -> int:
    """Return one block release time after validating its type."""
    release_time = block_data.get("release_time")
    if type(release_time) is not int:
        raise TypeError(f"release_time for block_id {block_id} must be an int.")
    return release_time


def _get_due_date(block_data: dict, block_id: int) -> int:
    """Return one block due date after validating its type."""
    due_date = block_data.get("due_date")
    if type(due_date) is not int:
        raise TypeError(f"due_date for block_id {block_id} must be an int.")
    return due_date


def _get_bay_preferences(block_data: dict, block_id: int) -> list[int | float]:
    """Return bay preference values for one block after basic validation."""
    bay_preferences = block_data.get("bay_preferences")
    if not isinstance(bay_preferences, list):
        raise TypeError(f"bay_preferences for block_id {block_id} must be a list.")
    return bay_preferences


def _get_time_overlapping_assignments(
    state: SolutionState,
    bay_id: int,
    entry_time: int,
    exit_time: int,
) -> list[Assignment]:
    """Return time-overlapping assignments in one bay under the official strict rule."""
    overlapping_assignments: list[Assignment] = []
    for assignment in state.get_bay_assignments_snapshot(bay_id):
        if entry_time < assignment.exit_time and assignment.entry_time < exit_time:
            overlapping_assignments.append(assignment)
    return overlapping_assignments


def _count_time_overlaps_in_snapshot(
    assignments: tuple[Assignment, ...],
    entry_time: int,
    exit_time: int,
) -> int:
    """Count time-overlapping assignments under the same strict interval rule."""
    overlap_count = 0
    for assignment in assignments:
        if _strict_interval_overlap(entry_time, exit_time, assignment.entry_time, assignment.exit_time):
            overlap_count += 1
    return overlap_count


def _build_obstacle_bboxes(
    prob_info: dict,
    assignments: list[Assignment],
) -> list[tuple[Assignment, tuple[float, float, float, float]]]:
    """Return world-coordinate AABBs for time-overlapping assignments."""
    bbox_cache: dict[tuple[int, int], tuple[float, float, float, float]] = {}
    obstacle_bboxes: list[tuple[Assignment, tuple[float, float, float, float]]] = []
    for assignment in assignments:
        if assignment is None:
            continue
        obstacle_bboxes.append((assignment, _get_world_bbox(assignment, bbox_cache, prob_info)))
    return obstacle_bboxes


def _build_entry_geometry_context(
    prob_info: dict,
    state: SolutionState,
    bay_id: int,
    entry_time: int,
    exit_time: int,
) -> _EntryGeometryContext:
    """Build one reusable same-entry obstacle context for CP and EP generation."""
    overlapping_assignments = tuple(_get_time_overlapping_assignments(state, bay_id, entry_time, exit_time))
    obstacle_bboxes = tuple(_build_obstacle_bboxes(prob_info, list(overlapping_assignments)))
    return _EntryGeometryContext(
        overlapping_assignments=overlapping_assignments,
        obstacle_bboxes=obstacle_bboxes,
    )


def _position_sort_key(
    position: tuple[int, int],
    local_bbox: tuple[float, float, float, float],
) -> tuple[float, int, int]:
    """Deterministic ordering for CP and EP positions."""
    x, y = position
    return (y + local_bbox[3], y, x)


def _position_is_inside_bay(
    position: tuple[int, int],
    local_bbox: tuple[float, float, float, float],
    bay_width,
    bay_height,
) -> bool:
    """Return True if a reference-point position keeps the AABB inside the bay."""
    return _is_bbox_inside_bay(position[0], position[1], local_bbox, bay_width, bay_height)


def _clamp_position_to_bay(
    position: tuple[int, int],
    local_bbox: tuple[float, float, float, float],
    bay_width,
    bay_height,
) -> tuple[int, int] | None:
    """Clamp one reference-point position into the integer feasible bay range."""
    min_x, min_y, max_x, max_y = local_bbox
    x_low = int(math.ceil(-min_x))
    x_high = int(math.floor(bay_width - max_x))
    y_low = int(math.ceil(-min_y))
    y_high = int(math.floor(bay_height - max_y))
    if x_low > x_high or y_low > y_high:
        return None
    x = min(max(position[0], x_low), x_high)
    y = min(max(position[1], y_low), y_high)
    return (int(x), int(y))


def _project_left(
    position: tuple[int, int],
    local_bbox: tuple[float, float, float, float],
    obstacle_bboxes: list[tuple[Assignment, tuple[float, float, float, float]]],
    bay_width,
    bay_height,
) -> tuple[int, int]:
    """Project one candidate position left until blocked by a bay wall or obstacle AABB."""
    x, y = position
    min_x, min_y, _, max_y = local_bbox
    current_min_x = x + min_x
    current_min_y = y + min_y
    current_max_y = y + max_y
    left_blocker = 0.0

    for _, obstacle_bbox in obstacle_bboxes:
        obs_min_x, obs_min_y, obs_max_x, obs_max_y = obstacle_bbox
        if _strict_interval_overlap(current_min_y, current_max_y, obs_min_y, obs_max_y) and obs_max_x <= current_min_x:
            left_blocker = max(left_blocker, obs_max_x)

    projected_x = int(math.ceil(left_blocker - min_x))
    clamped = _clamp_position_to_bay((projected_x, y), local_bbox, bay_width, bay_height)
    return clamped if clamped is not None else position


def _project_down(
    position: tuple[int, int],
    local_bbox: tuple[float, float, float, float],
    obstacle_bboxes: list[tuple[Assignment, tuple[float, float, float, float]]],
    bay_width,
    bay_height,
) -> tuple[int, int]:
    """Project one candidate position down until blocked by a bay wall or obstacle AABB."""
    x, y = position
    min_x, min_y, max_x, _ = local_bbox
    current_min_x = x + min_x
    current_max_x = x + max_x
    current_min_y = y + min_y
    lower_blocker = 0.0

    for _, obstacle_bbox in obstacle_bboxes:
        obs_min_x, obs_min_y, obs_max_x, obs_max_y = obstacle_bbox
        if _strict_interval_overlap(current_min_x, current_max_x, obs_min_x, obs_max_x) and obs_max_y <= current_min_y:
            lower_blocker = max(lower_blocker, obs_max_y)

    projected_y = int(math.ceil(lower_blocker - min_y))
    clamped = _clamp_position_to_bay((x, projected_y), local_bbox, bay_width, bay_height)
    return clamped if clamped is not None else position


def _generate_projection_seeds(
    local_bbox: tuple[float, float, float, float],
    obstacle_bboxes: list[tuple[Assignment, tuple[float, float, float, float]]],
    corner_points: tuple[tuple[int, int], ...],
    bay_width,
    bay_height,
) -> tuple[tuple[int, int], ...]:
    """Create deterministic seed positions for the projected CP+EP heuristic."""
    min_x, min_y, _, _ = local_bbox
    seeds: set[tuple[int, int]] = set(corner_points)
    for _, obstacle_bbox in obstacle_bboxes:
        obs_min_x, obs_min_y, obs_max_x, obs_max_y = obstacle_bbox
        raw_seeds = (
            (int(math.ceil(obs_min_x - min_x)), int(math.ceil(obs_min_y - min_y))),
            (int(math.ceil(obs_max_x - min_x)), int(math.ceil(obs_min_y - min_y))),
            (int(math.ceil(obs_min_x - min_x)), int(math.ceil(obs_max_y - min_y))),
            (int(math.ceil(obs_max_x - min_x)), int(math.ceil(obs_max_y - min_y))),
        )
        for seed in raw_seeds:
            clamped = _clamp_position_to_bay(seed, local_bbox, bay_width, bay_height)
            if clamped is not None:
                seeds.add(clamped)
    return tuple(sorted(seeds))


def _extract_failure_labels(result) -> tuple[str, ...]:
    """Extract deterministic failure labels from a final candidate-feasibility result."""
    labels: list[str] = [result.stage]
    if result.stage == "STATIC_FEASIBILITY":
        labels.append(result.static_result.stage)
    elif result.stage == "MANDATORY_CRANE":
        labels.append(result.mandatory_result.stage)
        labels.append(result.static_result.stage)
    elif result.stage == "EVENT_TIME_ORDER":
        if result.failed_event_stage is not None:
            labels.append(result.failed_event_stage)
        if result.mandatory_result.stage != "PASS":
            labels.append(result.mandatory_result.stage)
        if result.static_result.stage != "PASS":
            labels.append(result.static_result.stage)
    return tuple(label for label in labels if label != "PASS")


def _extract_failure_reason(result) -> str:
    """Extract one compact failure reason label from a final candidate-feasibility result."""
    return (
        result.failed_event_stage
        or (result.mandatory_result.stage if result.mandatory_result.stage != "PASS" else None)
        or (result.static_result.stage if result.static_result.stage != "PASS" else None)
        or result.reason
        or result.stage
    )


def _record_feasibility_result(statistics: dict[str, Any], result) -> None:
    """Accumulate one candidate feasibility result into global construction statistics."""
    statistics["final_feasibility_calls"] += 1
    if result.feasible:
        statistics["feasibility_passes"] += 1
        return

    statistics["feasibility_failures"] += 1
    for label in _extract_failure_labels(result):
        statistics["failure_stage_counts"][label] += 1
    statistics["failure_reason_counts"][_extract_failure_reason(result)] += 1


def get_edd_lpt_block_order(prob_info: dict) -> tuple[int, ...]:
    """Return the deterministic EDD + LPT processing order for all block ids."""
    _validate_prob_info_for_candidates(prob_info)

    def sort_key(block_id: int) -> tuple[int, int, int, int]:
        block_data = _get_block_data(prob_info, block_id)
        return (
            _get_due_date(block_data, block_id),
            -_get_processing_time(block_data, block_id),
            _get_release_time(block_data, block_id),
            block_id,
        )

    return tuple(sorted(range(len(prob_info["blocks"])), key=sort_key))


def get_preference_ordered_bays(prob_info: dict, block_id: int) -> tuple[int, ...]:
    """Return bay ids sorted by descending preference value and ascending bay id."""
    _validate_prob_info_for_candidates(prob_info)
    block_data = _get_block_data(prob_info, block_id)
    bay_preferences = _get_bay_preferences(block_data, block_id)
    if len(bay_preferences) != len(prob_info["bays"]):
        raise ValueError(
            f"bay_preferences length for block_id {block_id} does not match the number of bays."
        )
    return tuple(sorted(range(len(prob_info["bays"])), key=lambda bay_id: (-bay_preferences[bay_id], bay_id)))


def generate_entry_time_candidates(
    prob_info: dict,
    state: SolutionState,
    block_id: int,
    bay_id: int,
) -> tuple[int, ...]:
    """Return event-based entry-time candidates for one block and one bay."""
    _validate_prob_info_for_candidates(prob_info)
    state._validate_block_id(block_id)
    state._validate_bay_id(bay_id)

    block_data = _get_block_data(prob_info, block_id)
    release_time = _get_release_time(block_data, block_id)
    processing_time = _get_processing_time(block_data, block_id)
    _, entry_events, exit_events, latest_exit_time = state.get_bay_event_summary(bay_id)

    event_times: set[int] = set()
    for event_time in entry_events:
        if event_time >= release_time:
            event_times.add(event_time)
    for event_time in exit_events:
        if event_time >= release_time:
            event_times.add(event_time)

    candidate_times = {release_time}
    candidate_times.update(event_times)
    for event_time in event_times:
        shifted = event_time - processing_time
        if shifted >= release_time:
            candidate_times.add(shifted)

    tail_fallback_time = max(release_time, latest_exit_time)
    candidate_times.add(tail_fallback_time)
    return tuple(sorted(candidate_times))


def _validate_early_entry_limit(early_entry_limit: int | None) -> None:
    """Validate the optional early-entry limit for two-phase construction mode."""
    if early_entry_limit is None:
        return
    if not isinstance(early_entry_limit, int) or early_entry_limit <= 0:
        raise ValueError("early_entry_limit must be a positive integer or None.")


def generate_corner_points(
    prob_info: dict,
    state: SolutionState,
    block_id: int,
    bay_id: int,
    orient_idx: int,
    entry_time: int,
    exit_time: int,
    entry_context: _EntryGeometryContext | None = None,
) -> tuple[tuple[int, int], ...]:
    """Generate deterministic corner-point positions using only time-overlapping obstacles."""
    block_data = _get_block_data(prob_info, block_id)
    local_bbox = _compute_local_bbox(block_data, orient_idx, block_id)
    bay_width, bay_height = _get_bay_dimensions(prob_info, bay_id)
    if entry_context is None:
        entry_context = _build_entry_geometry_context(prob_info, state, bay_id, entry_time, exit_time)
    obstacle_bboxes = entry_context.obstacle_bboxes

    local_min_x, local_min_y, _, _ = local_bbox
    corner_points: set[tuple[int, int]] = {
        (int(math.ceil(-local_min_x)), int(math.ceil(-local_min_y))),
    }

    for _, obstacle_bbox in obstacle_bboxes:
        obs_min_x, obs_min_y, obs_max_x, obs_max_y = obstacle_bbox
        corner_points.add(
            (int(math.ceil(obs_max_x - local_min_x)), int(math.ceil(obs_min_y - local_min_y)))
        )
        corner_points.add(
            (int(math.ceil(obs_min_x - local_min_x)), int(math.ceil(obs_max_y - local_min_y)))
        )

    filtered_points = [
        point
        for point in corner_points
        if _position_is_inside_bay(point, local_bbox, bay_width, bay_height)
    ]
    return tuple(sorted(filtered_points, key=lambda point: _position_sort_key(point, local_bbox)))


def generate_extreme_points(
    prob_info: dict,
    state: SolutionState,
    block_id: int,
    bay_id: int,
    orient_idx: int,
    entry_time: int,
    exit_time: int,
    corner_points,
    entry_context: _EntryGeometryContext | None = None,
) -> tuple[tuple[int, int], ...]:
    """Generate projected AABB-based EP candidates after CP candidates fail."""
    block_data = _get_block_data(prob_info, block_id)
    local_bbox = _compute_local_bbox(block_data, orient_idx, block_id)
    bay_width, bay_height = _get_bay_dimensions(prob_info, bay_id)
    if entry_context is None:
        entry_context = _build_entry_geometry_context(prob_info, state, bay_id, entry_time, exit_time)
    obstacle_bboxes = entry_context.obstacle_bboxes
    seeds = _generate_projection_seeds(local_bbox, obstacle_bboxes, tuple(corner_points), bay_width, bay_height)

    corner_point_set = set(corner_points)
    extreme_points: set[tuple[int, int]] = set()

    for seed in seeds:
        for project_left_first in (True, False):
            position = seed
            seen_positions: set[tuple[int, int]] = set()
            for _ in range(6):
                if position in seen_positions:
                    break
                seen_positions.add(position)
                if project_left_first:
                    next_position = _project_down(
                        _project_left(position, local_bbox, obstacle_bboxes, bay_width, bay_height),
                        local_bbox,
                        obstacle_bboxes,
                        bay_width,
                        bay_height,
                    )
                else:
                    next_position = _project_left(
                        _project_down(position, local_bbox, obstacle_bboxes, bay_width, bay_height),
                        local_bbox,
                        obstacle_bboxes,
                        bay_width,
                        bay_height,
                    )
                if next_position == position:
                    break
                position = next_position

            if (
                position not in corner_point_set
                and _position_is_inside_bay(position, local_bbox, bay_width, bay_height)
            ):
                extreme_points.add(position)

    return tuple(sorted(extreme_points, key=lambda point: _position_sort_key(point, local_bbox)))


def _get_lower_left_cp_position(local_bbox: tuple[float, float, float, float]) -> tuple[int, int]:
    """Return the deterministic lower-left CP position for one local bounding box."""
    local_min_x, local_min_y, _, _ = local_bbox
    return (int(math.ceil(-local_min_x)), int(math.ceil(-local_min_y)))


def _find_earliest_feasible_assignment_in_bay_detailed(
    prob_info: dict,
    state: SolutionState,
    block_id: int,
    bay_id: int,
    *,
    deadline: float | None,
    statistics: dict[str, Any],
    max_cp_tests_per_entry: int | None = None,
    max_ep_tests_per_entry: int | None = None,
    all_entry_candidates: tuple[int, ...] | None = None,
    search_entry_candidates: tuple[int, ...] | None = None,
    enable_tail_fallback: bool = True,
    mark_entry_attempt_as_tail: bool = False,
    count_generated_candidates: bool = True,
) -> _BaySearchResult:
    """Return the earliest feasible assignment details for one block in one bay."""
    evaluate_final_candidate_feasibility, _, _ = _load_construction_dependencies()

    block_data = _get_block_data(prob_info, block_id)
    processing_time = _get_processing_time(block_data, block_id)
    bay_width, bay_height = _get_bay_dimensions(prob_info, bay_id)
    original_entry_candidates = (
        generate_entry_time_candidates(prob_info, state, block_id, bay_id)
        if all_entry_candidates is None
        else tuple(all_entry_candidates)
    )
    entry_candidates = (
        original_entry_candidates
        if search_entry_candidates is None
        else tuple(search_entry_candidates)
    )
    entry_rank_lookup = {entry_time: index for index, entry_time in enumerate(original_entry_candidates, start=1)}
    total_entry_candidates = len(original_entry_candidates)
    orientation_bboxes = _get_orientation_bbox_cache(prob_info, block_id)

    counts = {
        "entry_candidates_generated": total_entry_candidates if count_generated_candidates else 0,
        "entry_candidates_tested": 0,
        "orientation_candidates_tested": 0,
        "corner_points_generated": 0,
        "corner_points_tested": 0,
        "extreme_points_generated": 0,
        "extreme_points_tested": 0,
        "tested_position_candidates": 0,
        "feasibility_calls": 0,
        "cp_budget_hits": 0,
        "ep_budget_hits": 0,
        "cp_candidates_skipped": 0,
        "ep_candidates_skipped": 0,
    }
    failure_stage_counts: Counter[str] = Counter()
    failure_reason_counts: Counter[str] = Counter()
    entry_attempts: list[EntryAttemptRecord] = []
    explicit_tail_entries_tested = 0
    explicit_tail_feasibility_calls = 0
    if count_generated_candidates:
        statistics["entry_candidates_generated"] += total_entry_candidates

    def build_result(
        assignment: Assignment | None,
        position_source: str | None,
        *,
        timed_out: bool,
        selected_entry_index: int | None = None,
        selected_entry_time: int | None = None,
        first_success_cp_rank: int | None = None,
        first_success_ep_rank: int | None = None,
        tail_fallback_used: bool = False,
        regular_search_failed_before_tail: bool = False,
    ) -> _BaySearchResult:
        if mark_entry_attempt_as_tail:
            early_entries_tested = 0
            early_calls = 0
            tail_entries_tested = counts["entry_candidates_tested"] + explicit_tail_entries_tested
            tail_calls = counts["feasibility_calls"] + explicit_tail_feasibility_calls
        else:
            early_entries_tested = counts["entry_candidates_tested"]
            early_calls = counts["feasibility_calls"] - explicit_tail_feasibility_calls
            tail_entries_tested = explicit_tail_entries_tested
            tail_calls = explicit_tail_feasibility_calls
        return _BaySearchResult(
            assignment=assignment,
            position_source=position_source,
            failure_stage_counts=_finalize_counter(failure_stage_counts),
            failure_reason_counts=_finalize_counter(failure_reason_counts),
            selected_entry_index=selected_entry_index,
            selected_entry_time=selected_entry_time,
            first_success_cp_rank=first_success_cp_rank,
            first_success_ep_rank=first_success_ep_rank,
            selected_phase=(
                "TAIL"
                if assignment is not None and (tail_fallback_used or mark_entry_attempt_as_tail)
                else ("EARLY" if assignment is not None else "NONE")
            ),
            early_phase_entries_tested=early_entries_tested,
            early_phase_feasibility_calls=early_calls,
            tail_phase_entries_tested=tail_entries_tested,
            tail_phase_feasibility_calls=tail_calls,
            tail_fallback_used=tail_fallback_used,
            regular_search_failed_before_tail=regular_search_failed_before_tail,
            entry_attempts=tuple(entry_attempts),
            timed_out=timed_out,
            **counts,
        )

    budget_mode_enabled = max_cp_tests_per_entry is not None or max_ep_tests_per_entry is not None

    for entry_index, entry_time in enumerate(entry_candidates, start=1):
        if _check_deadline(deadline):
            return build_result(None, None, timed_out=True)

        counts["entry_candidates_tested"] += 1
        statistics["entry_candidates_tested"] += 1
        exit_time = entry_time + processing_time
        original_entry_index = entry_rank_lookup[entry_time]
        entry_context = _build_entry_geometry_context(prob_info, state, bay_id, entry_time, exit_time)
        cp_tested_count = 0
        ep_tested_count = 0
        cp_budget_hit = False
        ep_budget_hit = False
        cp_candidates_skipped = 0
        ep_candidates_skipped = 0

        for orient_idx in range(_get_num_orientations(block_data, block_id)):
            if _check_deadline(deadline):
                entry_attempts.append(
                    EntryAttemptRecord(
                        bay_id=bay_id,
                        entry_index=original_entry_index,
                        total_entry_candidates=total_entry_candidates,
                        entry_time=entry_time,
                        exit_time=exit_time,
                        is_tail_fallback=mark_entry_attempt_as_tail,
                        cp_tested_count=cp_tested_count,
                        ep_tested_count=ep_tested_count,
                        cp_budget_hit=cp_budget_hit,
                        ep_budget_hit=ep_budget_hit,
                        cp_candidates_skipped=cp_candidates_skipped,
                        ep_candidates_skipped=ep_candidates_skipped,
                        success_source=None,
                        first_success_cp_rank=None,
                        first_success_ep_rank=None,
                        fully_exhausted=False,
                        timed_out=True,
                    )
                )
                return build_result(None, None, timed_out=True)

            counts["orientation_candidates_tested"] += 1
            statistics["orientation_candidates_tested"] += 1
            local_bbox = orientation_bboxes[orient_idx]
            if not _bbox_can_fit_in_bay(local_bbox, bay_width, bay_height):
                continue

            corner_points = generate_corner_points(
                prob_info,
                state,
                block_id,
                bay_id,
                orient_idx,
                entry_time,
                exit_time,
                entry_context=entry_context,
            )
            counts["corner_points_generated"] += len(corner_points)
            statistics["corner_points_generated"] += len(corner_points)

            if max_cp_tests_per_entry is not None and cp_tested_count >= max_cp_tests_per_entry:
                cp_budget_hit = True
                skipped_now = len(corner_points)
                cp_candidates_skipped += skipped_now
                counts["cp_candidates_skipped"] += skipped_now
                statistics["cp_candidates_skipped_by_budget"] += skipped_now
            else:
                for point_index, (x, y) in enumerate(corner_points, start=1):
                    if _check_deadline(deadline):
                        entry_attempts.append(
                            EntryAttemptRecord(
                                bay_id=bay_id,
                                entry_index=original_entry_index,
                                total_entry_candidates=total_entry_candidates,
                                entry_time=entry_time,
                                exit_time=exit_time,
                                is_tail_fallback=mark_entry_attempt_as_tail,
                                cp_tested_count=cp_tested_count,
                                ep_tested_count=ep_tested_count,
                                cp_budget_hit=cp_budget_hit,
                                ep_budget_hit=ep_budget_hit,
                                cp_candidates_skipped=cp_candidates_skipped,
                                ep_candidates_skipped=ep_candidates_skipped,
                                success_source=None,
                                first_success_cp_rank=None,
                                first_success_ep_rank=None,
                                fully_exhausted=False,
                                timed_out=True,
                            )
                        )
                        return build_result(None, None, timed_out=True)
                    if not _position_is_inside_bay((x, y), local_bbox, bay_width, bay_height):
                        continue
                    if max_cp_tests_per_entry is not None and cp_tested_count >= max_cp_tests_per_entry:
                        cp_budget_hit = True
                        skipped_now = len(corner_points) - point_index + 1
                        cp_candidates_skipped += skipped_now
                        counts["cp_candidates_skipped"] += skipped_now
                        statistics["cp_candidates_skipped_by_budget"] += skipped_now
                        break

                    counts["corner_points_tested"] += 1
                    counts["tested_position_candidates"] += 1
                    counts["feasibility_calls"] += 1
                    cp_tested_count += 1
                    statistics["corner_points_tested"] += 1
                    statistics["tested_position_candidates"] = statistics.get("tested_position_candidates", 0) + 1

                    candidate = Assignment(
                        block_id=block_id,
                        bay_id=bay_id,
                        orient_idx=orient_idx,
                        x=x,
                        y=y,
                        entry_time=entry_time,
                        exit_time=exit_time,
                    )
                    result = evaluate_final_candidate_feasibility(prob_info, state, candidate)
                    _record_feasibility_result(statistics, result)
                    if result.feasible:
                        entry_attempts.append(
                            EntryAttemptRecord(
                                bay_id=bay_id,
                                entry_index=original_entry_index,
                                total_entry_candidates=total_entry_candidates,
                                entry_time=entry_time,
                                exit_time=exit_time,
                                is_tail_fallback=mark_entry_attempt_as_tail,
                                cp_tested_count=cp_tested_count,
                                ep_tested_count=ep_tested_count,
                                cp_budget_hit=cp_budget_hit,
                                ep_budget_hit=ep_budget_hit,
                                cp_candidates_skipped=cp_candidates_skipped,
                                ep_candidates_skipped=ep_candidates_skipped,
                                success_source="CP",
                                first_success_cp_rank=cp_tested_count,
                                first_success_ep_rank=None,
                                fully_exhausted=False,
                                timed_out=False,
                            )
                        )
                        return build_result(
                            candidate,
                            "CP",
                            timed_out=False,
                            selected_entry_index=original_entry_index,
                            selected_entry_time=entry_time,
                            first_success_cp_rank=cp_tested_count,
                        )
                    for label in _extract_failure_labels(result):
                        failure_stage_counts[label] += 1
                    failure_reason_counts[_extract_failure_reason(result)] += 1

            if cp_budget_hit:
                counts["cp_budget_hits"] += 1
                statistics["cp_budget_hits"] += 1
                statistics["entries_cp_budget_exhausted"] += 1

            extreme_points = generate_extreme_points(
                prob_info,
                state,
                block_id,
                bay_id,
                orient_idx,
                entry_time,
                exit_time,
                corner_points,
                entry_context=entry_context,
            )
            counts["extreme_points_generated"] += len(extreme_points)
            statistics["extreme_points_generated"] += len(extreme_points)

            if max_ep_tests_per_entry is not None and ep_tested_count >= max_ep_tests_per_entry:
                ep_budget_hit = True
                skipped_now = len(extreme_points)
                ep_candidates_skipped += skipped_now
                counts["ep_candidates_skipped"] += skipped_now
                statistics["ep_candidates_skipped_by_budget"] += skipped_now
            else:
                for point_index, (x, y) in enumerate(extreme_points, start=1):
                    if _check_deadline(deadline):
                        entry_attempts.append(
                            EntryAttemptRecord(
                                bay_id=bay_id,
                                entry_index=original_entry_index,
                                total_entry_candidates=total_entry_candidates,
                                entry_time=entry_time,
                                exit_time=exit_time,
                                is_tail_fallback=mark_entry_attempt_as_tail,
                                cp_tested_count=cp_tested_count,
                                ep_tested_count=ep_tested_count,
                                cp_budget_hit=cp_budget_hit,
                                ep_budget_hit=ep_budget_hit,
                                cp_candidates_skipped=cp_candidates_skipped,
                                ep_candidates_skipped=ep_candidates_skipped,
                                success_source=None,
                                first_success_cp_rank=None,
                                first_success_ep_rank=None,
                                fully_exhausted=False,
                                timed_out=True,
                            )
                        )
                        return build_result(None, None, timed_out=True)
                    if not _position_is_inside_bay((x, y), local_bbox, bay_width, bay_height):
                        continue
                    if max_ep_tests_per_entry is not None and ep_tested_count >= max_ep_tests_per_entry:
                        ep_budget_hit = True
                        skipped_now = len(extreme_points) - point_index + 1
                        ep_candidates_skipped += skipped_now
                        counts["ep_candidates_skipped"] += skipped_now
                        statistics["ep_candidates_skipped_by_budget"] += skipped_now
                        break

                    counts["extreme_points_tested"] += 1
                    counts["tested_position_candidates"] += 1
                    counts["feasibility_calls"] += 1
                    ep_tested_count += 1
                    statistics["extreme_points_tested"] += 1
                    statistics["tested_position_candidates"] = statistics.get("tested_position_candidates", 0) + 1

                    candidate = Assignment(
                        block_id=block_id,
                        bay_id=bay_id,
                        orient_idx=orient_idx,
                        x=x,
                        y=y,
                        entry_time=entry_time,
                        exit_time=exit_time,
                    )
                    result = evaluate_final_candidate_feasibility(prob_info, state, candidate)
                    _record_feasibility_result(statistics, result)
                    if result.feasible:
                        entry_attempts.append(
                            EntryAttemptRecord(
                                bay_id=bay_id,
                                entry_index=original_entry_index,
                                total_entry_candidates=total_entry_candidates,
                                entry_time=entry_time,
                                exit_time=exit_time,
                                is_tail_fallback=mark_entry_attempt_as_tail,
                                cp_tested_count=cp_tested_count,
                                ep_tested_count=ep_tested_count,
                                cp_budget_hit=cp_budget_hit,
                                ep_budget_hit=ep_budget_hit,
                                cp_candidates_skipped=cp_candidates_skipped,
                                ep_candidates_skipped=ep_candidates_skipped,
                                success_source="EP",
                                first_success_cp_rank=None,
                                first_success_ep_rank=ep_tested_count,
                                fully_exhausted=False,
                                timed_out=False,
                            )
                        )
                        return build_result(
                            candidate,
                            "EP",
                            timed_out=False,
                            selected_entry_index=original_entry_index,
                            selected_entry_time=entry_time,
                            first_success_ep_rank=ep_tested_count,
                        )
                    for label in _extract_failure_labels(result):
                        failure_stage_counts[label] += 1
                    failure_reason_counts[_extract_failure_reason(result)] += 1

            if ep_budget_hit:
                counts["ep_budget_hits"] += 1
                statistics["ep_budget_hits"] += 1
                statistics["entries_ep_budget_exhausted"] += 1

            if cp_budget_hit or ep_budget_hit:
                break

        entry_attempts.append(
            EntryAttemptRecord(
                bay_id=bay_id,
                entry_index=original_entry_index,
                total_entry_candidates=total_entry_candidates,
                entry_time=entry_time,
                exit_time=exit_time,
                is_tail_fallback=mark_entry_attempt_as_tail,
                cp_tested_count=cp_tested_count,
                ep_tested_count=ep_tested_count,
                cp_budget_hit=cp_budget_hit,
                ep_budget_hit=ep_budget_hit,
                cp_candidates_skipped=cp_candidates_skipped,
                ep_candidates_skipped=ep_candidates_skipped,
                success_source=None,
                first_success_cp_rank=None,
                first_success_ep_rank=None,
                fully_exhausted=True,
                timed_out=False,
            )
        )

    if budget_mode_enabled and entry_candidates and enable_tail_fallback:
        tail_entry_index = entry_rank_lookup[entry_candidates[-1]]
        tail_entry_time = entry_candidates[-1]
        tail_exit_time = tail_entry_time + processing_time
        statistics["tail_fallback_attempts"] += 1
        explicit_tail_entries_tested = 1

        for orient_idx in range(_get_num_orientations(block_data, block_id)):
            if _check_deadline(deadline):
                return build_result(
                    None,
                    None,
                    timed_out=True,
                    tail_fallback_used=False,
                    regular_search_failed_before_tail=True,
                )

            counts["orientation_candidates_tested"] += 1
            statistics["orientation_candidates_tested"] += 1
            local_bbox = orientation_bboxes[orient_idx]
            if not _bbox_can_fit_in_bay(local_bbox, bay_width, bay_height):
                continue

            tail_position = _get_lower_left_cp_position(local_bbox)
            if not _position_is_inside_bay(tail_position, local_bbox, bay_width, bay_height):
                continue

            counts["corner_points_generated"] += 1
            counts["corner_points_tested"] += 1
            counts["tested_position_candidates"] += 1
            counts["feasibility_calls"] += 1
            explicit_tail_feasibility_calls += 1
            statistics["corner_points_generated"] += 1
            statistics["corner_points_tested"] += 1
            statistics["tested_position_candidates"] = statistics.get("tested_position_candidates", 0) + 1

            candidate = Assignment(
                block_id=block_id,
                bay_id=bay_id,
                orient_idx=orient_idx,
                x=tail_position[0],
                y=tail_position[1],
                entry_time=tail_entry_time,
                exit_time=tail_exit_time,
            )
            result = evaluate_final_candidate_feasibility(prob_info, state, candidate)
            _record_feasibility_result(statistics, result)
            if result.feasible:
                statistics["tail_fallback_successes"] += 1
                entry_attempts.append(
                    EntryAttemptRecord(
                        bay_id=bay_id,
                        entry_index=tail_entry_index,
                        total_entry_candidates=total_entry_candidates,
                        entry_time=tail_entry_time,
                        exit_time=tail_exit_time,
                        is_tail_fallback=True,
                        cp_tested_count=1,
                        ep_tested_count=0,
                        cp_budget_hit=False,
                        ep_budget_hit=False,
                        cp_candidates_skipped=0,
                        ep_candidates_skipped=0,
                        success_source="CP",
                        first_success_cp_rank=1,
                        first_success_ep_rank=None,
                        fully_exhausted=False,
                        timed_out=False,
                    )
                )
                return build_result(
                    candidate,
                    "CP",
                    timed_out=False,
                    selected_entry_index=tail_entry_index,
                    selected_entry_time=tail_entry_time,
                    first_success_cp_rank=1,
                    tail_fallback_used=True,
                    regular_search_failed_before_tail=True,
                )
            for label in _extract_failure_labels(result):
                failure_stage_counts[label] += 1
            failure_reason_counts[_extract_failure_reason(result)] += 1

        statistics["tail_fallback_failures"] += 1

    return build_result(
        None,
        None,
        timed_out=False,
        tail_fallback_used=False,
        regular_search_failed_before_tail=(budget_mode_enabled and enable_tail_fallback),
    )


def find_earliest_feasible_assignment_in_bay(
    prob_info: dict,
    state: SolutionState,
    block_id: int,
    bay_id: int,
    *,
    deadline: float | None,
    statistics: dict[str, Any],
    max_cp_tests_per_entry: int | None = None,
    max_ep_tests_per_entry: int | None = None,
) -> Assignment | None:
    """Return the earliest feasible assignment for one block in one bay, or None if none exists."""
    return _find_earliest_feasible_assignment_in_bay_detailed(
        prob_info,
        state,
        block_id,
        bay_id,
        deadline=deadline,
        statistics=statistics,
        max_cp_tests_per_entry=max_cp_tests_per_entry,
        max_ep_tests_per_entry=max_ep_tests_per_entry,
    ).assignment


def construct_initial_solution(
    prob_info: dict,
    timelimit: float = 60.0,
    *,
    max_cp_tests_per_entry: int | None = None,
    max_ep_tests_per_entry: int | None = None,
    early_entry_limit: int | None = None,
    verbose: bool = False,
) -> InitialConstructionResult:
    """Construct the first complete feasible initial solution with an EDD+LPT heuristic."""
    _, compute_objective_delta, compute_objective_value = _load_construction_dependencies()
    _validate_early_entry_limit(early_entry_limit)

    start_time = time.perf_counter()
    deadline = start_time + max(0.0, float(timelimit))
    state = SolutionState(prob_info)
    block_order = get_edd_lpt_block_order(prob_info)
    statistics = _make_initial_statistics(
        max_cp_tests_per_entry=max_cp_tests_per_entry,
        max_ep_tests_per_entry=max_ep_tests_per_entry,
        early_entry_limit=early_entry_limit,
    )
    placement_records: list[PlacementRecord] = []
    block_diagnostics: list[BlockDiagnosticRecord] = []
    failed_block_id: int | None = None
    failure_reason: str | None = None
    timed_out = False
    middle_skip_call_cap = (
        (max_cp_tests_per_entry + max_ep_tests_per_entry)
        if max_cp_tests_per_entry is not None and max_ep_tests_per_entry is not None
        else 0
    )

    for order_index, block_id in enumerate(block_order):
        if _check_deadline(deadline):
            failed_block_id = block_id
            failure_reason = "TIME_LIMIT"
            timed_out = True
            break

        block_start = time.perf_counter()
        statistics["blocks_attempted"] += 1
        block_data = _get_block_data(prob_info, block_id)
        due_date = _get_due_date(block_data, block_id)
        processing_time = _get_processing_time(block_data, block_id)
        release_time = _get_release_time(block_data, block_id)
        preference_ordered_bays = get_preference_ordered_bays(prob_info, block_id)
        bay_preference_rank_lookup = {
            bay_id: bay_rank
            for bay_rank, bay_id in enumerate(preference_ordered_bays, start=1)
        }

        selected_assignment: Assignment | None = None
        selected_position_source: str | None = None
        selected_entry_index: int | None = None
        selected_entry_original_rank: int | None = None
        selected_entry_candidates: int | None = None
        first_success_cp_rank: int | None = None
        first_success_ep_rank: int | None = None
        selected_phase = "NONE"
        selected_by_tail_jump = False
        selected_bay_preference_rank: int | None = None
        early_entry_limit_used = early_entry_limit
        bays_early_tested = 0
        early_entries_tested = 0
        early_phase_calls = 0
        entered_tail_phase = False
        tail_bays_tested = 0
        tail_entries_tested = 0
        tail_phase_calls = 0
        middle_entries_skipped = 0
        tail_fallback_used = False
        regular_search_failed_before_tail = False
        tested_bays = 0
        generated_entry_candidates = 0
        tested_time_candidates = 0
        orientation_candidates_tested = 0
        corner_points_generated = 0
        corner_points_tested = 0
        extreme_points_generated = 0
        extreme_points_tested = 0
        tested_position_candidates = 0
        feasibility_calls = 0
        cp_budget_hits = 0
        ep_budget_hits = 0
        cp_candidates_skipped = 0
        ep_candidates_skipped = 0
        block_failure_stage_counts: Counter[str] = Counter()
        block_failure_reason_counts: Counter[str] = Counter()
        block_entry_attempts: list[EntryAttemptRecord] = []

        def absorb_bay_search(bay_search: _BaySearchResult, *, phase_label: str) -> None:
            nonlocal generated_entry_candidates
            nonlocal tested_time_candidates
            nonlocal orientation_candidates_tested
            nonlocal corner_points_generated
            nonlocal corner_points_tested
            nonlocal extreme_points_generated
            nonlocal extreme_points_tested
            nonlocal tested_position_candidates
            nonlocal feasibility_calls
            nonlocal cp_budget_hits
            nonlocal ep_budget_hits
            nonlocal cp_candidates_skipped
            nonlocal ep_candidates_skipped
            nonlocal bays_early_tested
            nonlocal early_entries_tested
            nonlocal early_phase_calls
            nonlocal tail_bays_tested
            nonlocal tail_entries_tested
            nonlocal tail_phase_calls

            generated_entry_candidates += bay_search.entry_candidates_generated
            tested_time_candidates += bay_search.entry_candidates_tested
            orientation_candidates_tested += bay_search.orientation_candidates_tested
            corner_points_generated += bay_search.corner_points_generated
            corner_points_tested += bay_search.corner_points_tested
            extreme_points_generated += bay_search.extreme_points_generated
            extreme_points_tested += bay_search.extreme_points_tested
            tested_position_candidates += bay_search.tested_position_candidates
            feasibility_calls += bay_search.feasibility_calls
            cp_budget_hits += bay_search.cp_budget_hits
            ep_budget_hits += bay_search.ep_budget_hits
            cp_candidates_skipped += bay_search.cp_candidates_skipped
            ep_candidates_skipped += bay_search.ep_candidates_skipped
            block_failure_stage_counts.update(bay_search.failure_stage_counts)
            block_failure_reason_counts.update(bay_search.failure_reason_counts)
            block_entry_attempts.extend(bay_search.entry_attempts)

            if phase_label == "EARLY":
                bays_early_tested += 1
                early_entries_tested += bay_search.early_phase_entries_tested
                early_phase_calls += bay_search.early_phase_feasibility_calls
                statistics["early_phase_entries_tested"] += bay_search.early_phase_entries_tested
                statistics["early_phase_feasibility_calls"] += bay_search.early_phase_feasibility_calls
            else:
                tail_bays_tested += 1
                tail_entries_tested += bay_search.tail_phase_entries_tested
                tail_phase_calls += bay_search.tail_phase_feasibility_calls
                statistics["tail_phase_bays_tested"] += 1
                statistics["tail_entries_tested"] += bay_search.tail_phase_entries_tested
                statistics["tail_phase_feasibility_calls"] += bay_search.tail_phase_feasibility_calls

        if early_entry_limit is None:
            for bay_id in preference_ordered_bays:
                if _check_deadline(deadline):
                    failed_block_id = block_id
                    failure_reason = "TIME_LIMIT"
                    timed_out = True
                    break

                statistics["bays_tested"] += 1
                tested_bays += 1
                bay_search = _find_earliest_feasible_assignment_in_bay_detailed(
                    prob_info,
                    state,
                    block_id,
                    bay_id,
                    deadline=deadline,
                    statistics=statistics,
                    max_cp_tests_per_entry=max_cp_tests_per_entry,
                    max_ep_tests_per_entry=max_ep_tests_per_entry,
                )
                absorb_bay_search(bay_search, phase_label="EARLY")
                tail_entries_tested += bay_search.tail_phase_entries_tested
                tail_phase_calls += bay_search.tail_phase_feasibility_calls
                if bay_search.tail_phase_entries_tested > 0:
                    entered_tail_phase = True
                    tail_bays_tested += 1
                    statistics["tail_phase_bays_tested"] += 1
                    statistics["tail_entries_tested"] += bay_search.tail_phase_entries_tested
                    statistics["tail_phase_feasibility_calls"] += bay_search.tail_phase_feasibility_calls

                if bay_search.timed_out:
                    failed_block_id = block_id
                    failure_reason = "TIME_LIMIT"
                    timed_out = True
                    break

                if bay_search.assignment is not None:
                    selected_assignment = bay_search.assignment
                    selected_position_source = bay_search.position_source
                    selected_entry_index = bay_search.selected_entry_index
                    selected_entry_original_rank = bay_search.selected_entry_index
                    selected_entry_candidates = bay_search.entry_candidates_generated
                    first_success_cp_rank = bay_search.first_success_cp_rank
                    first_success_ep_rank = bay_search.first_success_ep_rank
                    tail_fallback_used = bay_search.tail_fallback_used
                    regular_search_failed_before_tail = bay_search.regular_search_failed_before_tail
                    selected_phase = bay_search.selected_phase
                    selected_bay_preference_rank = bay_preference_rank_lookup[bay_id]
                    break
        else:
            bay_contexts: list[dict[str, Any]] = []
            for bay_rank, bay_id in enumerate(preference_ordered_bays, start=1):
                all_entries = generate_entry_time_candidates(prob_info, state, block_id, bay_id)
                early_entries = all_entries[:early_entry_limit]
                tail_entry_time = all_entries[-1]
                duplicate_tail = tail_entry_time in early_entries
                skipped_middle = max(0, len(all_entries) - len(early_entries) - (0 if duplicate_tail else 1))
                bay_contexts.append(
                    {
                        "bay_id": bay_id,
                        "all_entries": all_entries,
                        "early_entries": early_entries,
                        "tail_entry_time": tail_entry_time,
                        "tail_duplicate": duplicate_tail,
                        "middle_entries_skipped": skipped_middle,
                        "preference_rank": bay_rank,
                    }
                )

            for bay_context in bay_contexts:
                if _check_deadline(deadline):
                    failed_block_id = block_id
                    failure_reason = "TIME_LIMIT"
                    timed_out = True
                    break

                statistics["bays_tested"] += 1
                tested_bays += 1
                bay_search = _find_earliest_feasible_assignment_in_bay_detailed(
                    prob_info,
                    state,
                    block_id,
                    bay_context["bay_id"],
                    deadline=deadline,
                    statistics=statistics,
                    max_cp_tests_per_entry=max_cp_tests_per_entry,
                    max_ep_tests_per_entry=max_ep_tests_per_entry,
                    all_entry_candidates=bay_context["all_entries"],
                    search_entry_candidates=bay_context["early_entries"],
                    enable_tail_fallback=False,
                    mark_entry_attempt_as_tail=False,
                    count_generated_candidates=True,
                )
                absorb_bay_search(bay_search, phase_label="EARLY")

                if bay_search.timed_out:
                    failed_block_id = block_id
                    failure_reason = "TIME_LIMIT"
                    timed_out = True
                    break

                if bay_search.assignment is not None:
                    selected_assignment = bay_search.assignment
                    selected_position_source = bay_search.position_source
                    selected_entry_index = bay_search.selected_entry_index
                    selected_entry_original_rank = bay_search.selected_entry_index
                    selected_entry_candidates = len(bay_context["all_entries"])
                    first_success_cp_rank = bay_search.first_success_cp_rank
                    first_success_ep_rank = bay_search.first_success_ep_rank
                    selected_phase = "EARLY"
                    selected_bay_preference_rank = bay_context["preference_rank"]
                    break

            if not timed_out and selected_assignment is None:
                entered_tail_phase = True
                statistics["blocks_entering_tail_phase"] += 1
                middle_entries_skipped = sum(int(item["middle_entries_skipped"]) for item in bay_contexts)
                statistics["middle_entries_skipped"] += middle_entries_skipped
                statistics["estimated_calls_avoided_by_middle_skip"] += middle_entries_skipped * middle_skip_call_cap

                for bay_context in bay_contexts:
                    if bay_context["tail_duplicate"]:
                        statistics["duplicate_tail_entries_skipped"] += 1
                        continue

                    if _check_deadline(deadline):
                        failed_block_id = block_id
                        failure_reason = "TIME_LIMIT"
                        timed_out = True
                        break

                    statistics["bays_tested"] += 1
                    tested_bays += 1
                    bay_search = _find_earliest_feasible_assignment_in_bay_detailed(
                        prob_info,
                        state,
                        block_id,
                        bay_context["bay_id"],
                        deadline=deadline,
                        statistics=statistics,
                        max_cp_tests_per_entry=max_cp_tests_per_entry,
                        max_ep_tests_per_entry=max_ep_tests_per_entry,
                        all_entry_candidates=bay_context["all_entries"],
                        search_entry_candidates=(bay_context["tail_entry_time"],),
                        enable_tail_fallback=False,
                        mark_entry_attempt_as_tail=True,
                        count_generated_candidates=False,
                    )
                    absorb_bay_search(bay_search, phase_label="TAIL")

                    if bay_search.timed_out:
                        failed_block_id = block_id
                        failure_reason = "TIME_LIMIT"
                        timed_out = True
                        break

                    if bay_search.assignment is not None:
                        selected_assignment = bay_search.assignment
                        selected_position_source = bay_search.position_source
                        selected_entry_index = bay_search.selected_entry_index
                        selected_entry_original_rank = bay_search.selected_entry_index
                        selected_entry_candidates = len(bay_context["all_entries"])
                        first_success_cp_rank = bay_search.first_success_cp_rank
                        first_success_ep_rank = bay_search.first_success_ep_rank
                        tail_fallback_used = True
                        regular_search_failed_before_tail = True
                        selected_phase = "TAIL"
                        selected_by_tail_jump = True
                        selected_bay_preference_rank = bay_context["preference_rank"]
                        break

                if not timed_out and selected_assignment is None:
                    statistics["blocks_failed_after_tail_phase"] += 1

        block_elapsed_seconds = time.perf_counter() - block_start
        block_failure_reason = None if selected_assignment is not None and not timed_out else ("TIME_LIMIT" if timed_out else "NO_FEASIBLE_ASSIGNMENT")
        selected_bay_preference = (
            _get_bay_preferences(block_data, block_id)[selected_assignment.bay_id]
            if selected_assignment is not None
            else None
        )
        tardiness = (
            max(0.0, selected_assignment.exit_time - due_date)
            if selected_assignment is not None
            else None
        )
        block_diagnostics.append(
            BlockDiagnosticRecord(
                block_id=block_id,
                order_index=order_index,
                due_date=due_date,
                processing_time=processing_time,
                release_time=release_time,
                success=selected_assignment is not None and not timed_out,
                failure_reason=block_failure_reason,
                selected_bay_id=None if selected_assignment is None else selected_assignment.bay_id,
                selected_bay_preference=selected_bay_preference,
                selected_orient_idx=None if selected_assignment is None else selected_assignment.orient_idx,
                selected_x=None if selected_assignment is None else selected_assignment.x,
                selected_y=None if selected_assignment is None else selected_assignment.y,
                entry_time=None if selected_assignment is None else selected_assignment.entry_time,
                exit_time=None if selected_assignment is None else selected_assignment.exit_time,
                selected_entry_index=selected_entry_index,
                selected_entry_original_rank=selected_entry_original_rank,
                selected_entry_candidates=selected_entry_candidates,
                first_success_cp_rank=first_success_cp_rank,
                first_success_ep_rank=first_success_ep_rank,
                tardiness=tardiness,
                position_source=selected_position_source,
                early_entry_limit=early_entry_limit_used,
                bays_early_tested=bays_early_tested,
                early_entries_tested=early_entries_tested,
                early_phase_calls=early_phase_calls,
                entered_tail_phase=entered_tail_phase,
                tail_bays_tested=tail_bays_tested,
                tail_entries_tested=tail_entries_tested,
                tail_phase_calls=tail_phase_calls,
                selected_phase=selected_phase,
                selected_by_tail_jump=selected_by_tail_jump,
                selected_bay_preference_rank=selected_bay_preference_rank,
                middle_entries_skipped=middle_entries_skipped,
                tail_tardiness=(tardiness if selected_phase == "TAIL" else None),
                tail_fallback_used=tail_fallback_used,
                regular_search_failed_before_tail=regular_search_failed_before_tail,
                tested_bays=tested_bays,
                entry_candidates_generated=generated_entry_candidates,
                entry_candidates_tested=tested_time_candidates,
                orientation_candidates_tested=orientation_candidates_tested,
                corner_points_generated=corner_points_generated,
                corner_points_tested=corner_points_tested,
                extreme_points_generated=extreme_points_generated,
                extreme_points_tested=extreme_points_tested,
                tested_position_candidates=tested_position_candidates,
                feasibility_calls=feasibility_calls,
                cp_budget_hits=cp_budget_hits,
                ep_budget_hits=ep_budget_hits,
                cp_candidates_skipped=cp_candidates_skipped,
                ep_candidates_skipped=ep_candidates_skipped,
                feasibility_calls_saved_estimate=cp_candidates_skipped + ep_candidates_skipped,
                failure_stage_counts=_finalize_counter(block_failure_stage_counts),
                failure_reason_counts=_finalize_counter(block_failure_reason_counts),
                entry_attempts=tuple(block_entry_attempts),
                elapsed_seconds=block_elapsed_seconds,
            )
        )
        if cp_budget_hits > 0:
            statistics["blocks_with_cp_budget_hit"] += 1
        if ep_budget_hits > 0:
            statistics["blocks_with_ep_budget_hit"] += 1
        statistics["estimated_saved_feasibility_calls"] += cp_candidates_skipped + ep_candidates_skipped

        if timed_out:
            break

        if selected_assignment is None:
            failed_block_id = block_id
            failure_reason = "NO_FEASIBLE_ASSIGNMENT"
            break

        insert_change = AssignmentChange(
            block_id=block_id,
            old_assignment=None,
            new_assignment=selected_assignment,
        )
        objective_delta = compute_objective_delta(prob_info, state, insert_change)
        state.apply_change(insert_change)
        state.validate_internal_state()

        statistics["blocks_placed"] += 1
        tardiness = max(0.0, selected_assignment.exit_time - due_date)
        if tardiness > 0:
            statistics["tardy_block_count"] += 1
            statistics["total_tardiness"] += tardiness
        if selected_position_source == "CP":
            statistics["selected_cp_count"] += 1
        elif selected_position_source == "EP":
            statistics["selected_ep_count"] += 1
        if selected_phase == "EARLY":
            statistics["blocks_selected_in_early_phase"] += 1
        elif selected_phase == "TAIL":
            statistics["blocks_selected_by_tail_jump"] += 1
        if tail_fallback_used:
            statistics["blocks_selected_by_tail_fallback"] += 1
            statistics["tail_fallback_tardiness"] += tardiness
        statistics["maximum_entry_time"] = max(statistics["maximum_entry_time"], selected_assignment.entry_time)
        statistics["maximum_exit_time"] = max(statistics["maximum_exit_time"], selected_assignment.exit_time)

        placement_record = PlacementRecord(
            block_id=block_id,
            order_index=order_index,
            due_date=due_date,
            processing_time=processing_time,
            release_time=release_time,
            selected_bay_id=selected_assignment.bay_id,
            selected_bay_preference=_get_bay_preferences(block_data, block_id)[selected_assignment.bay_id],
            selected_orient_idx=selected_assignment.orient_idx,
            selected_x=selected_assignment.x,
            selected_y=selected_assignment.y,
            entry_time=selected_assignment.entry_time,
            exit_time=selected_assignment.exit_time,
            tardiness=tardiness,
            position_source=selected_position_source or "UNKNOWN",
            objective_delta=objective_delta,
            tested_bays=tested_bays,
            tested_time_candidates=tested_time_candidates,
            tested_position_candidates=tested_position_candidates,
            feasibility_calls=feasibility_calls,
            selected_entry_index=selected_entry_index,
            selected_entry_original_rank=selected_entry_original_rank,
            first_success_cp_rank=first_success_cp_rank,
            first_success_ep_rank=first_success_ep_rank,
            cp_budget_hits=cp_budget_hits,
            ep_budget_hits=ep_budget_hits,
            cp_candidates_skipped=cp_candidates_skipped,
            ep_candidates_skipped=ep_candidates_skipped,
            early_entry_limit=early_entry_limit_used,
            bays_early_tested=bays_early_tested,
            early_entries_tested=early_entries_tested,
            early_phase_calls=early_phase_calls,
            entered_tail_phase=entered_tail_phase,
            tail_bays_tested=tail_bays_tested,
            tail_entries_tested=tail_entries_tested,
            tail_phase_calls=tail_phase_calls,
            selected_phase=selected_phase,
            selected_by_tail_jump=selected_by_tail_jump,
            selected_bay_preference_rank=selected_bay_preference_rank,
            middle_entries_skipped=middle_entries_skipped,
            tail_tardiness=(tardiness if selected_phase == "TAIL" else None),
            tail_fallback_used=tail_fallback_used,
            regular_search_failed_before_tail=regular_search_failed_before_tail,
            feasibility_calls_saved_estimate=cp_candidates_skipped + ep_candidates_skipped,
            elapsed_seconds=block_elapsed_seconds,
        )
        placement_records.append(placement_record)

        if verbose:
            tardy_note = f" tardiness={tardiness:.0f}" if tardiness > 0 else ""
            print(
                f"[construction] order={order_index:03d} block={block_id:03d} "
                f"bay={selected_assignment.bay_id} orient={selected_assignment.orient_idx} "
                f"pos=({selected_assignment.x},{selected_assignment.y}) "
                f"interval=[{selected_assignment.entry_time},{selected_assignment.exit_time}) "
                f"source={selected_position_source} phase={selected_phase}{tardy_note}"
            )

    objective_value = compute_objective_value(prob_info, state)
    runtime_seconds = time.perf_counter() - start_time
    success = (
        not timed_out
        and failure_reason is None
        and len(state.assignments) == len(prob_info["blocks"])
        and objective_value.is_complete is True
    )

    return InitialConstructionResult(
        success=success,
        state=state,
        failed_block_id=failed_block_id,
        placed_block_count=len(state.assignments),
        total_block_count=len(prob_info["blocks"]),
        runtime_seconds=runtime_seconds,
        timed_out=timed_out,
        failure_reason=failure_reason,
        block_order=block_order,
        placement_records=tuple(placement_records),
        block_diagnostics=tuple(block_diagnostics),
        statistics=_finalize_statistics(statistics),
        objective_value=objective_value,
    )


def _coarse_quality_entry_limit(early_entry_limit: int | None, order_index: int, total_blocks: int) -> int:
    """Return the Level 1 ENTRY limit, shrinking it slightly for late blocks."""
    base_limit = 3 if early_entry_limit is None else max(1, int(early_entry_limit))
    progress = 0.0 if total_blocks <= 0 else order_index / max(1, total_blocks)
    if progress >= 0.85:
        return max(1, min(base_limit, 2))
    if progress >= 0.65:
        return max(1, min(base_limit, 3))
    return base_limit


def _coarse_quality_position_limit(limit: int | None, order_index: int, total_blocks: int, default_limit: int) -> int:
    """Return the Level 1 CP/EP budget, shrinking it slightly for late blocks."""
    base_limit = default_limit if limit is None else max(1, int(limit))
    progress = 0.0 if total_blocks <= 0 else order_index / max(1, total_blocks)
    if progress >= 0.85:
        return max(2, min(base_limit, max(2, default_limit // 2)))
    if progress >= 0.65:
        return max(3, min(base_limit, default_limit))
    return base_limit


def _compute_level1_block_budget_seconds(
    *,
    remaining_time: float,
    remaining_blocks: int,
    progress_ratio: float,
) -> float:
    """Return the Level 1 time budget for one block."""
    average_time = remaining_time / max(1, remaining_blocks)
    if progress_ratio >= 0.85:
        return min(0.15, max(0.03, average_time * 0.35))
    if progress_ratio >= 0.65:
        return min(0.20, max(0.04, average_time * 0.45))
    return min(0.30, max(0.05, average_time * 0.55))


def _bbox_area(bbox: tuple[float, float, float, float]) -> float:
    """Return one axis-aligned bounding-box area."""
    min_x, min_y, max_x, max_y = bbox
    return max(0.0, max_x - min_x) * max(0.0, max_y - min_y)


def rank_bays_for_completion(
    prob_info: dict,
    state: SolutionState,
    block_id: int,
    bay_ids: tuple[int, ...],
) -> tuple[dict[str, Any], ...]:
    """Rank bays for completion search using overlap, occupancy, bay size, and preference."""
    block_data = _get_block_data(prob_info, block_id)
    processing_time = _get_processing_time(block_data, block_id)
    release_time = _get_release_time(block_data, block_id)
    bay_preferences = _get_bay_preferences(block_data, block_id)
    ranked: list[dict[str, Any]] = []

    for bay_id in bay_ids:
        bay_width, bay_height = _get_bay_dimensions(prob_info, bay_id)
        bay_area = float(bay_width) * float(bay_height)
        _, _, _, latest_exit_time = state.get_bay_event_summary(bay_id)
        tail_entry = max(release_time, latest_exit_time)
        tail_exit = tail_entry + processing_time
        entry_context = _build_entry_geometry_context(prob_info, state, bay_id, tail_entry, tail_exit)
        overlap_count = len(entry_context.overlapping_assignments)
        occupied_area = sum(_bbox_area(obstacle_bbox) for _, obstacle_bbox in entry_context.obstacle_bboxes)
        occupancy_ratio = (occupied_area / bay_area) if bay_area > 0 else float("inf")
        ranked.append(
            {
                "bay_id": bay_id,
                "tail_entry_time": tail_entry,
                "overlap_count": overlap_count,
                "occupancy_ratio": occupancy_ratio,
                "bay_area": bay_area,
                "preference": bay_preferences[bay_id],
            }
        )

    ranked.sort(
        key=lambda item: (
            item["overlap_count"],
            item["occupancy_ratio"],
            -item["bay_area"],
            -item["preference"],
            item["bay_id"],
        )
    )
    return tuple(ranked)


def generate_completion_entry_times(
    prob_info: dict,
    state: SolutionState,
    block_id: int,
    bay_id: int,
    *,
    early_count: int = 2,
    late_count: int = 2,
    prefer_lower_overlap: bool = False,
) -> _CompletionEntryOrdering:
    """Generate Level 2 ENTRY candidates and optional overlap-aware ordering metadata."""
    block_data = _get_block_data(prob_info, block_id)
    release_time = _get_release_time(block_data, block_id)
    processing_time = _get_processing_time(block_data, block_id)
    _, _, _, latest_exit_time = state.get_bay_event_summary(bay_id)
    tail_entry = max(release_time, latest_exit_time)

    ordered_candidates: list[int] = []
    seen_times: set[int] = set()

    def push(entry_time: int) -> None:
        if entry_time in seen_times:
            return
        seen_times.add(entry_time)
        ordered_candidates.append(int(entry_time))

    for offset in range(max(1, early_count)):
        push(release_time + offset)
    push(tail_entry)
    for offset in range(1, max(1, late_count) + 1):
        push(tail_entry + offset)

    original_entries = tuple(ordered_candidates)
    overlap_sort_start = time.perf_counter()
    bay_assignments = state.get_bay_assignments_snapshot(bay_id)
    overlap_counts = tuple(
        (
            entry_time,
            _count_time_overlaps_in_snapshot(
                bay_assignments,
                entry_time,
                entry_time + processing_time,
            ),
        )
        for entry_time in original_entries
    )
    overlap_sort_seconds = time.perf_counter() - overlap_sort_start

    if prefer_lower_overlap:
        ordered_entries = tuple(
            entry_time
            for entry_time, _ in sorted(
                overlap_counts,
                key=lambda item: (item[1], item[0]),
            )
        )
    else:
        ordered_entries = original_entries

    return _CompletionEntryOrdering(
        ordered_entries=ordered_entries,
        original_entries=original_entries,
        overlap_counts=overlap_counts,
        overlap_sort_seconds=overlap_sort_seconds,
    )


def generate_completion_positions(
    prob_info: dict,
    state: SolutionState,
    block_id: int,
    bay_id: int,
    orient_idx: int,
    entry_time: int,
    exit_time: int,
    *,
    completion_cp_take: int = 2,
    completion_ep_take: int = 2,
    completion_edge_take: int = 4,
) -> tuple[tuple[str, tuple[int, int]], ...]:
    """Generate coarse completion positions: corners, edges, then a few CP/EP candidates."""
    block_data = _get_block_data(prob_info, block_id)
    local_bbox = _compute_local_bbox(block_data, orient_idx, block_id)
    bay_width, bay_height = _get_bay_dimensions(prob_info, bay_id)
    entry_context = _build_entry_geometry_context(prob_info, state, bay_id, entry_time, exit_time)
    obstacle_bboxes = entry_context.obstacle_bboxes
    min_x, min_y, max_x, max_y = local_bbox
    x_low = int(math.ceil(-min_x))
    x_high = int(math.floor(bay_width - max_x))
    y_low = int(math.ceil(-min_y))
    y_high = int(math.floor(bay_height - max_y))

    positions: list[tuple[str, tuple[int, int]]] = []
    seen_positions: set[tuple[int, int]] = set()

    def push(label: str, position: tuple[int, int]) -> None:
        if position in seen_positions:
            return
        if not _position_is_inside_bay(position, local_bbox, bay_width, bay_height):
            return
        seen_positions.add(position)
        positions.append((label, (int(position[0]), int(position[1]))))

    corner_positions = (
        ("CORNER_LL", (x_low, y_low)),
        ("CORNER_LU", (x_low, y_high)),
        ("CORNER_RL", (x_high, y_low)),
        ("CORNER_RU", (x_high, y_high)),
    )
    for label, position in corner_positions:
        push(label, position)

    for obstacle_index, (_, obstacle_bbox) in enumerate(obstacle_bboxes):
        if obstacle_index >= max(0, completion_edge_take):
            break
        obs_min_x, obs_min_y, obs_max_x, obs_max_y = obstacle_bbox
        push("EDGE_RIGHT", (int(math.ceil(obs_max_x - min_x)), int(math.ceil(obs_min_y - min_y))))
        push("EDGE_TOP", (int(math.ceil(obs_min_x - min_x)), int(math.ceil(obs_max_y - min_y))))

    corner_points = generate_corner_points(
        prob_info,
        state,
        block_id,
        bay_id,
        orient_idx,
        entry_time,
        exit_time,
        entry_context=entry_context,
    )
    for position in corner_points[: max(0, completion_cp_take)]:
        push("CP", position)

    extreme_points = generate_extreme_points(
        prob_info,
        state,
        block_id,
        bay_id,
        orient_idx,
        entry_time,
        exit_time,
        tuple(corner_points),
        entry_context=entry_context,
    )
    for position in extreme_points[: max(0, completion_ep_take)]:
        push("EP", position)

    return tuple(positions)


def try_quality_placement(
    prob_info: dict,
    state: SolutionState,
    block_id: int,
    preference_ordered_bays: tuple[int, ...],
    *,
    deadline: float,
    block_time_budget_seconds: float,
    statistics: dict[str, Any],
    quality_entry_limit: int,
    quality_cp_limit: int,
    quality_ep_limit: int,
) -> _PlacementSearchResult:
    """Run a limited quality search and keep the best feasible candidate by objective delta."""
    _, compute_objective_delta, _ = _load_construction_dependencies()
    block_deadline = min(deadline, time.perf_counter() + max(0.0, block_time_budget_seconds))
    tested_bays = 0
    generated_entry_candidates = 0
    tested_time_candidates = 0
    orientation_candidates_tested = 0
    corner_points_generated = 0
    corner_points_tested = 0
    extreme_points_generated = 0
    extreme_points_tested = 0
    tested_position_candidates = 0
    feasibility_calls = 0
    cp_budget_hits = 0
    ep_budget_hits = 0
    cp_candidates_skipped = 0
    ep_candidates_skipped = 0
    failure_stage_counts: Counter[str] = Counter()
    failure_reason_counts: Counter[str] = Counter()
    entry_attempts: list[EntryAttemptRecord] = []
    best_result: tuple[tuple[float, int, int], _PlacementSearchResult] | None = None
    feasible_candidate_count = 0

    for bay_rank, bay_id in enumerate(preference_ordered_bays, start=1):
        if _check_deadline(deadline):
            return _PlacementSearchResult(
                assignment=None,
                position_source=None,
                selected_level="LEVEL1",
                selection_reason="GLOBAL_TIME_LIMIT",
                objective_delta=None,
                selected_entry_index=None,
                selected_entry_candidates=None,
                first_success_cp_rank=None,
                first_success_ep_rank=None,
                used_tail_entry=False,
                timed_out=True,
                tested_bays=tested_bays,
                entry_candidates_generated=generated_entry_candidates,
                entry_candidates_tested=tested_time_candidates,
                orientation_candidates_tested=orientation_candidates_tested,
                corner_points_generated=corner_points_generated,
                corner_points_tested=corner_points_tested,
                extreme_points_generated=extreme_points_generated,
                extreme_points_tested=extreme_points_tested,
                tested_position_candidates=tested_position_candidates,
                feasibility_calls=feasibility_calls,
                cp_budget_hits=cp_budget_hits,
                ep_budget_hits=ep_budget_hits,
                cp_candidates_skipped=cp_candidates_skipped,
                ep_candidates_skipped=ep_candidates_skipped,
                failure_stage_counts=_finalize_counter(failure_stage_counts),
                failure_reason_counts=_finalize_counter(failure_reason_counts),
                entry_attempts=tuple(entry_attempts),
            )

        if _check_deadline(block_deadline):
            break

        tested_bays += 1
        statistics["bays_tested"] += 1
        all_entries = generate_entry_time_candidates(prob_info, state, block_id, bay_id)
        early_entries = all_entries[: max(1, quality_entry_limit)]
        bay_search = _find_earliest_feasible_assignment_in_bay_detailed(
            prob_info,
            state,
            block_id,
            bay_id,
            deadline=block_deadline,
            statistics=statistics,
            max_cp_tests_per_entry=quality_cp_limit,
            max_ep_tests_per_entry=quality_ep_limit,
            all_entry_candidates=all_entries,
            search_entry_candidates=early_entries,
            enable_tail_fallback=False,
            mark_entry_attempt_as_tail=False,
            count_generated_candidates=True,
        )

        generated_entry_candidates += bay_search.entry_candidates_generated
        tested_time_candidates += bay_search.entry_candidates_tested
        orientation_candidates_tested += bay_search.orientation_candidates_tested
        corner_points_generated += bay_search.corner_points_generated
        corner_points_tested += bay_search.corner_points_tested
        extreme_points_generated += bay_search.extreme_points_generated
        extreme_points_tested += bay_search.extreme_points_tested
        tested_position_candidates += bay_search.tested_position_candidates
        feasibility_calls += bay_search.feasibility_calls
        cp_budget_hits += bay_search.cp_budget_hits
        ep_budget_hits += bay_search.ep_budget_hits
        cp_candidates_skipped += bay_search.cp_candidates_skipped
        ep_candidates_skipped += bay_search.ep_candidates_skipped
        failure_stage_counts.update(bay_search.failure_stage_counts)
        failure_reason_counts.update(bay_search.failure_reason_counts)
        entry_attempts.extend(bay_search.entry_attempts)

        if bay_search.assignment is None:
            continue

        feasible_candidate_count += 1
        objective_delta = compute_objective_delta(
            prob_info,
            state,
            AssignmentChange(
                block_id=block_id,
                old_assignment=None,
                new_assignment=bay_search.assignment,
            ),
        )
        result = _PlacementSearchResult(
            assignment=bay_search.assignment,
            position_source=bay_search.position_source,
            selected_level="LEVEL1",
            selection_reason="BEST_OBJECTIVE_DELTA",
            objective_delta=objective_delta,
            selected_entry_index=bay_search.selected_entry_index,
            selected_entry_candidates=len(all_entries),
            first_success_cp_rank=bay_search.first_success_cp_rank,
            first_success_ep_rank=bay_search.first_success_ep_rank,
            used_tail_entry=False,
            timed_out=False,
            tested_bays=tested_bays,
            entry_candidates_generated=generated_entry_candidates,
            entry_candidates_tested=tested_time_candidates,
            orientation_candidates_tested=orientation_candidates_tested,
            corner_points_generated=corner_points_generated,
            corner_points_tested=corner_points_tested,
            extreme_points_generated=extreme_points_generated,
            extreme_points_tested=extreme_points_tested,
            tested_position_candidates=tested_position_candidates,
            feasibility_calls=feasibility_calls,
            cp_budget_hits=cp_budget_hits,
            ep_budget_hits=ep_budget_hits,
            cp_candidates_skipped=cp_candidates_skipped,
            ep_candidates_skipped=ep_candidates_skipped,
            failure_stage_counts=_finalize_counter(failure_stage_counts),
            failure_reason_counts=_finalize_counter(failure_reason_counts),
            entry_attempts=tuple(entry_attempts),
        )
        ranking_key = (
            objective_delta.delta_objective,
            bay_rank,
            bay_search.selected_entry_index if bay_search.selected_entry_index is not None else 10**9,
        )
        if best_result is None or ranking_key < best_result[0]:
            best_result = (ranking_key, result)

    if best_result is not None:
        best = best_result[1]
        return _PlacementSearchResult(
            assignment=best.assignment,
            position_source=best.position_source,
            selected_level=best.selected_level,
            selection_reason=f"BEST_OBJECTIVE_DELTA_AMONG_{feasible_candidate_count}",
            objective_delta=best.objective_delta,
            selected_entry_index=best.selected_entry_index,
            selected_entry_candidates=best.selected_entry_candidates,
            first_success_cp_rank=best.first_success_cp_rank,
            first_success_ep_rank=best.first_success_ep_rank,
            used_tail_entry=False,
            timed_out=False,
            tested_bays=tested_bays,
            entry_candidates_generated=generated_entry_candidates,
            entry_candidates_tested=tested_time_candidates,
            orientation_candidates_tested=orientation_candidates_tested,
            corner_points_generated=corner_points_generated,
            corner_points_tested=corner_points_tested,
            extreme_points_generated=extreme_points_generated,
            extreme_points_tested=extreme_points_tested,
            tested_position_candidates=tested_position_candidates,
            feasibility_calls=feasibility_calls,
            cp_budget_hits=cp_budget_hits,
            ep_budget_hits=ep_budget_hits,
            cp_candidates_skipped=cp_candidates_skipped,
            ep_candidates_skipped=ep_candidates_skipped,
            failure_stage_counts=_finalize_counter(failure_stage_counts),
            failure_reason_counts=_finalize_counter(failure_reason_counts),
            entry_attempts=tuple(entry_attempts),
        )

    return _PlacementSearchResult(
        assignment=None,
        position_source=None,
        selected_level="LEVEL1",
        selection_reason=("BLOCK_TIME_BUDGET_EXCEEDED" if _check_deadline(block_deadline) else "NO_FEASIBLE_CANDIDATE"),
        objective_delta=None,
        selected_entry_index=None,
        selected_entry_candidates=None,
        first_success_cp_rank=None,
        first_success_ep_rank=None,
        used_tail_entry=False,
        timed_out=False,
        tested_bays=tested_bays,
        entry_candidates_generated=generated_entry_candidates,
        entry_candidates_tested=tested_time_candidates,
        orientation_candidates_tested=orientation_candidates_tested,
        corner_points_generated=corner_points_generated,
        corner_points_tested=corner_points_tested,
        extreme_points_generated=extreme_points_generated,
        extreme_points_tested=extreme_points_tested,
        tested_position_candidates=tested_position_candidates,
        feasibility_calls=feasibility_calls,
        cp_budget_hits=cp_budget_hits,
        ep_budget_hits=ep_budget_hits,
        cp_candidates_skipped=cp_candidates_skipped,
        ep_candidates_skipped=ep_candidates_skipped,
        failure_stage_counts=_finalize_counter(failure_stage_counts),
        failure_reason_counts=_finalize_counter(failure_reason_counts),
        entry_attempts=tuple(entry_attempts),
    )


def try_completion_placement(
    prob_info: dict,
    state: SolutionState,
    block_id: int,
    bay_ids: tuple[int, ...],
    *,
    deadline: float,
    statistics: dict[str, Any],
    completion_cp_take: int = 2,
    completion_ep_take: int = 2,
) -> _PlacementSearchResult:
    """Run a fast completion-focused first-feasible search."""
    evaluate_final_candidate_feasibility, compute_objective_delta, _ = _load_construction_dependencies()
    block_data = _get_block_data(prob_info, block_id)
    processing_time = _get_processing_time(block_data, block_id)
    tested_bays = 0
    entry_candidates_generated = 0
    entry_candidates_tested = 0
    orientation_candidates_tested = 0
    corner_points_generated = 0
    corner_points_tested = 0
    extreme_points_generated = 0
    extreme_points_tested = 0
    tested_position_candidates = 0
    feasibility_calls = 0
    failure_stage_counts: Counter[str] = Counter()
    failure_reason_counts: Counter[str] = Counter()
    selection_reason = "NO_FEASIBLE_CANDIDATE"
    level2_first_entry_before_sort: int | None = None
    level2_first_entry_after_sort: int | None = None
    level2_entry_sort_seconds_total = 0.0

    for bay_context in rank_bays_for_completion(prob_info, state, block_id, bay_ids):
        if _check_deadline(deadline):
            return _PlacementSearchResult(
                assignment=None,
                position_source=None,
                selected_level="LEVEL2",
                selection_reason="GLOBAL_TIME_LIMIT",
                objective_delta=None,
                selected_entry_index=None,
                selected_entry_candidates=None,
                first_success_cp_rank=None,
                first_success_ep_rank=None,
                used_tail_entry=False,
                timed_out=True,
                tested_bays=tested_bays,
                entry_candidates_generated=entry_candidates_generated,
                entry_candidates_tested=entry_candidates_tested,
                orientation_candidates_tested=orientation_candidates_tested,
                corner_points_generated=corner_points_generated,
                corner_points_tested=corner_points_tested,
                extreme_points_generated=extreme_points_generated,
                extreme_points_tested=extreme_points_tested,
                tested_position_candidates=tested_position_candidates,
                feasibility_calls=feasibility_calls,
                cp_budget_hits=0,
                ep_budget_hits=0,
                cp_candidates_skipped=0,
                ep_candidates_skipped=0,
                failure_stage_counts=_finalize_counter(failure_stage_counts),
                failure_reason_counts=_finalize_counter(failure_reason_counts),
                entry_attempts=(),
                level2_first_entry_before_sort=level2_first_entry_before_sort,
                level2_first_entry_after_sort=level2_first_entry_after_sort,
                level2_entry_sort_seconds=level2_entry_sort_seconds_total,
            )

        bay_id = bay_context["bay_id"]
        tested_bays += 1
        statistics["bays_tested"] += 1
        entry_ordering = generate_completion_entry_times(
            prob_info,
            state,
            block_id,
            bay_id,
            prefer_lower_overlap=True,
        )
        entry_times = entry_ordering.ordered_entries
        entry_original_rank_lookup = {
            entry_time: index
            for index, entry_time in enumerate(entry_ordering.original_entries, start=1)
        }
        entry_overlap_count_lookup = dict(entry_ordering.overlap_counts)
        level2_first_entry_before_sort = (
            entry_ordering.original_entries[0]
            if entry_ordering.original_entries
            else None
        )
        level2_first_entry_after_sort = (
            entry_ordering.ordered_entries[0]
            if entry_ordering.ordered_entries
            else None
        )
        level2_entry_sort_seconds_total += entry_ordering.overlap_sort_seconds
        statistics["level2_entry_candidates_total"] += len(entry_ordering.original_entries)
        statistics["level2_entry_sort_seconds"] += entry_ordering.overlap_sort_seconds
        tail_entry_time = bay_context["tail_entry_time"]
        entry_candidates_generated += len(entry_ordering.original_entries)

        for entry_index, entry_time in enumerate(entry_times, start=1):
            if _check_deadline(deadline):
                return _PlacementSearchResult(
                    assignment=None,
                    position_source=None,
                    selected_level="LEVEL2",
                    selection_reason="GLOBAL_TIME_LIMIT",
                    objective_delta=None,
                    selected_entry_index=None,
                    selected_entry_candidates=len(entry_times),
                    first_success_cp_rank=None,
                    first_success_ep_rank=None,
                    used_tail_entry=False,
                    timed_out=True,
                    tested_bays=tested_bays,
                    entry_candidates_generated=entry_candidates_generated,
                    entry_candidates_tested=entry_candidates_tested,
                    orientation_candidates_tested=orientation_candidates_tested,
                    corner_points_generated=corner_points_generated,
                    corner_points_tested=corner_points_tested,
                    extreme_points_generated=extreme_points_generated,
                    extreme_points_tested=extreme_points_tested,
                    tested_position_candidates=tested_position_candidates,
                    feasibility_calls=feasibility_calls,
                    cp_budget_hits=0,
                    ep_budget_hits=0,
                    cp_candidates_skipped=0,
                    ep_candidates_skipped=0,
                    failure_stage_counts=_finalize_counter(failure_stage_counts),
                    failure_reason_counts=_finalize_counter(failure_reason_counts),
                    entry_attempts=(),
                    level2_first_entry_before_sort=level2_first_entry_before_sort,
                    level2_first_entry_after_sort=level2_first_entry_after_sort,
                    level2_entry_sort_seconds=level2_entry_sort_seconds_total,
                )

            entry_candidates_tested += 1
            statistics["entry_candidates_tested"] += 1
            exit_time = entry_time + processing_time
            for orient_idx in range(_get_num_orientations(block_data, block_id)):
                orientation_candidates_tested += 1
                statistics["orientation_candidates_tested"] += 1
                local_bbox = _compute_local_bbox(block_data, orient_idx, block_id)
                bay_width, bay_height = _get_bay_dimensions(prob_info, bay_id)
                if not _bbox_can_fit_in_bay(local_bbox, bay_width, bay_height):
                    continue

                positions = generate_completion_positions(
                    prob_info,
                    state,
                    block_id,
                    bay_id,
                    orient_idx,
                    entry_time,
                    exit_time,
                    completion_cp_take=completion_cp_take,
                    completion_ep_take=completion_ep_take,
                )
                corner_points_generated += sum(1 for label, _ in positions if label in {"CORNER_LL", "CORNER_LU", "CORNER_RL", "CORNER_RU", "EDGE_RIGHT", "EDGE_TOP", "CP"})
                extreme_points_generated += sum(1 for label, _ in positions if label == "EP")
                statistics["corner_points_generated"] += sum(1 for label, _ in positions if label in {"CORNER_LL", "CORNER_LU", "CORNER_RL", "CORNER_RU", "EDGE_RIGHT", "EDGE_TOP", "CP"})
                statistics["extreme_points_generated"] += sum(1 for label, _ in positions if label == "EP")

                for position_source, (x, y) in positions:
                    if _check_deadline(deadline):
                        return _PlacementSearchResult(
                            assignment=None,
                            position_source=None,
                            selected_level="LEVEL2",
                            selection_reason="GLOBAL_TIME_LIMIT",
                            objective_delta=None,
                            selected_entry_index=None,
                            selected_entry_candidates=len(entry_times),
                            first_success_cp_rank=None,
                            first_success_ep_rank=None,
                            used_tail_entry=False,
                            timed_out=True,
                            tested_bays=tested_bays,
                            entry_candidates_generated=entry_candidates_generated,
                            entry_candidates_tested=entry_candidates_tested,
                            orientation_candidates_tested=orientation_candidates_tested,
                            corner_points_generated=corner_points_generated,
                            corner_points_tested=corner_points_tested,
                            extreme_points_generated=extreme_points_generated,
                            extreme_points_tested=extreme_points_tested,
                            tested_position_candidates=tested_position_candidates,
                            feasibility_calls=feasibility_calls,
                            cp_budget_hits=0,
                            ep_budget_hits=0,
                            cp_candidates_skipped=0,
                            ep_candidates_skipped=0,
                            failure_stage_counts=_finalize_counter(failure_stage_counts),
                            failure_reason_counts=_finalize_counter(failure_reason_counts),
                            entry_attempts=(),
                            level2_first_entry_before_sort=level2_first_entry_before_sort,
                            level2_first_entry_after_sort=level2_first_entry_after_sort,
                            level2_entry_sort_seconds=level2_entry_sort_seconds_total,
                        )

                    tested_position_candidates += 1
                    feasibility_calls += 1
                    statistics["tested_position_candidates"] = statistics.get("tested_position_candidates", 0) + 1
                    statistics["final_feasibility_calls"] += 1
                    if position_source == "EP":
                        extreme_points_tested += 1
                        statistics["extreme_points_tested"] += 1
                    else:
                        corner_points_tested += 1
                        statistics["corner_points_tested"] += 1

                    candidate = Assignment(
                        block_id=block_id,
                        bay_id=bay_id,
                        orient_idx=orient_idx,
                        x=x,
                        y=y,
                        entry_time=entry_time,
                        exit_time=exit_time,
                    )
                    result = evaluate_final_candidate_feasibility(prob_info, state, candidate)
                    if result.feasible:
                        statistics["feasibility_passes"] += 1
                        objective_delta = compute_objective_delta(
                            prob_info,
                            state,
                            AssignmentChange(
                                block_id=block_id,
                                old_assignment=None,
                                new_assignment=candidate,
                            ),
                        )
                        used_tail_entry = entry_time == tail_entry_time
                        if used_tail_entry:
                            selection_reason = f"FIRST_FEASIBLE_TAIL_{position_source}"
                        else:
                            selection_reason = f"FIRST_FEASIBLE_{position_source}"
                        return _PlacementSearchResult(
                            assignment=candidate,
                            position_source=position_source,
                            selected_level="LEVEL2",
                            selection_reason=selection_reason,
                            objective_delta=objective_delta,
                            selected_entry_index=entry_index,
                            selected_entry_candidates=len(entry_ordering.original_entries),
                            first_success_cp_rank=(1 if position_source == "CP" else None),
                            first_success_ep_rank=(1 if position_source == "EP" else None),
                            used_tail_entry=used_tail_entry,
                            timed_out=False,
                            tested_bays=tested_bays,
                            entry_candidates_generated=entry_candidates_generated,
                            entry_candidates_tested=entry_candidates_tested,
                            orientation_candidates_tested=orientation_candidates_tested,
                            corner_points_generated=corner_points_generated,
                            corner_points_tested=corner_points_tested,
                            extreme_points_generated=extreme_points_generated,
                            extreme_points_tested=extreme_points_tested,
                            tested_position_candidates=tested_position_candidates,
                            feasibility_calls=feasibility_calls,
                            cp_budget_hits=0,
                            ep_budget_hits=0,
                            cp_candidates_skipped=0,
                            ep_candidates_skipped=0,
                            failure_stage_counts=_finalize_counter(failure_stage_counts),
                            failure_reason_counts=_finalize_counter(failure_reason_counts),
                            entry_attempts=(),
                            selected_entry_original_rank=entry_original_rank_lookup.get(entry_time),
                            level2_first_entry_before_sort=level2_first_entry_before_sort,
                            level2_first_entry_after_sort=level2_first_entry_after_sort,
                            level2_selected_entry_overlap_count=entry_overlap_count_lookup.get(entry_time),
                            level2_entry_sort_seconds=level2_entry_sort_seconds_total,
                        )

                    statistics["feasibility_failures"] += 1
                    for label in _extract_failure_labels(result):
                        failure_stage_counts[label] += 1
                        statistics["failure_stage_counts"][label] += 1
                    reason = _extract_failure_reason(result)
                    failure_reason_counts[reason] += 1
                    statistics["failure_reason_counts"][reason] += 1

    return _PlacementSearchResult(
        assignment=None,
        position_source=None,
        selected_level="LEVEL2",
        selection_reason=selection_reason,
        objective_delta=None,
        selected_entry_index=None,
        selected_entry_candidates=None,
        first_success_cp_rank=None,
        first_success_ep_rank=None,
        used_tail_entry=False,
        timed_out=False,
        tested_bays=tested_bays,
        entry_candidates_generated=entry_candidates_generated,
        entry_candidates_tested=entry_candidates_tested,
        orientation_candidates_tested=orientation_candidates_tested,
        corner_points_generated=corner_points_generated,
        corner_points_tested=corner_points_tested,
        extreme_points_generated=extreme_points_generated,
        extreme_points_tested=extreme_points_tested,
        tested_position_candidates=tested_position_candidates,
        feasibility_calls=feasibility_calls,
        cp_budget_hits=0,
        ep_budget_hits=0,
        cp_candidates_skipped=0,
        ep_candidates_skipped=0,
        failure_stage_counts=_finalize_counter(failure_stage_counts),
        failure_reason_counts=_finalize_counter(failure_reason_counts),
        entry_attempts=(),
        level2_first_entry_before_sort=level2_first_entry_before_sort,
        level2_first_entry_after_sort=level2_first_entry_after_sort,
        level2_entry_sort_seconds=level2_entry_sort_seconds_total,
    )


def construct_complete_solution(
    prob_info: dict,
    timelimit: float = 60.0,
    *,
    construction_time_ratio: float = 0.30,
    minimum_time_per_block: float = 0.40,
    max_cp_tests_per_entry: int | None = None,
    max_ep_tests_per_entry: int | None = None,
    early_entry_limit: int | None = None,
    completion_cp_take: int = 2,
    completion_ep_take: int = 2,
    debug: bool = False,
    verbose: bool = False,
) -> InitialConstructionResult:
    """Construct a complete feasible solution with Level 1 quality search and Level 2 completion search."""
    _, compute_objective_delta, compute_objective_value = _load_construction_dependencies()
    start_time = time.perf_counter()
    construction_budget = max(0.0, float(timelimit)) * max(0.0, float(construction_time_ratio))
    deadline = start_time + construction_budget
    state = SolutionState(prob_info)
    block_order = get_edd_lpt_block_order(prob_info)
    statistics = _make_initial_statistics(
        max_cp_tests_per_entry=max_cp_tests_per_entry,
        max_ep_tests_per_entry=max_ep_tests_per_entry,
        early_entry_limit=early_entry_limit,
    )
    placement_records: list[PlacementRecord] = []
    block_diagnostics: list[BlockDiagnosticRecord] = []
    failed_block_id: int | None = None
    failure_reason: str | None = None
    timed_out = False

    for order_index, block_id in enumerate(block_order):
        if _check_deadline(deadline):
            failed_block_id = block_id
            failure_reason = "TIME_LIMIT"
            timed_out = True
            break

        block_start = time.perf_counter()
        statistics["blocks_attempted"] += 1
        block_data = _get_block_data(prob_info, block_id)
        due_date = _get_due_date(block_data, block_id)
        processing_time = _get_processing_time(block_data, block_id)
        release_time = _get_release_time(block_data, block_id)
        preference_ordered_bays = get_preference_ordered_bays(prob_info, block_id)
        bay_preference_rank_lookup = {
            bay_id: bay_rank
            for bay_rank, bay_id in enumerate(preference_ordered_bays, start=1)
        }

        remaining_blocks = len(block_order) - len(state.assignments)
        remaining_time = max(0.0, deadline - time.perf_counter())
        progress_ratio = order_index / max(1, len(block_order))
        quality_entry_limit = _coarse_quality_entry_limit(early_entry_limit, order_index, len(block_order))
        quality_cp_limit = _coarse_quality_position_limit(max_cp_tests_per_entry, order_index, len(block_order), 12)
        quality_ep_limit = _coarse_quality_position_limit(max_ep_tests_per_entry, order_index, len(block_order), 12)
        block_time_budget = _compute_level1_block_budget_seconds(
            remaining_time=remaining_time,
            remaining_blocks=remaining_blocks,
            progress_ratio=progress_ratio,
        )
        use_completion_mode = remaining_time / max(1, remaining_blocks) < minimum_time_per_block

        selected_result: _PlacementSearchResult | None = None
        if use_completion_mode:
            statistics["completion_mode_trigger_remaining_time"] += 1
        else:
            selected_result = try_quality_placement(
                prob_info,
                state,
                block_id,
                preference_ordered_bays,
                deadline=deadline,
                block_time_budget_seconds=block_time_budget,
                statistics=statistics,
                quality_entry_limit=quality_entry_limit,
                quality_cp_limit=quality_cp_limit,
                quality_ep_limit=quality_ep_limit,
            )
            if selected_result.timed_out:
                failed_block_id = block_id
                failure_reason = "TIME_LIMIT"
                timed_out = True
            elif selected_result.assignment is None:
                if selected_result.selection_reason == "BLOCK_TIME_BUDGET_EXCEEDED":
                    statistics["completion_mode_trigger_block_budget"] += 1
                else:
                    statistics["completion_mode_trigger_no_feasible"] += 1
                use_completion_mode = True

        if timed_out:
            break

        if use_completion_mode:
            selected_result = try_completion_placement(
                prob_info,
                state,
                block_id,
                preference_ordered_bays,
                deadline=deadline,
                statistics=statistics,
                completion_cp_take=completion_cp_take,
                completion_ep_take=completion_ep_take,
            )
            if selected_result.timed_out:
                failed_block_id = block_id
                failure_reason = "TIME_LIMIT"
                timed_out = True
                break

        assert selected_result is not None
        block_elapsed_seconds = time.perf_counter() - block_start

        if selected_result.assignment is None:
            failed_block_id = block_id
            failure_reason = "NO_FEASIBLE_ASSIGNMENT"
            block_diagnostics.append(
                BlockDiagnosticRecord(
                    block_id=block_id,
                    order_index=order_index,
                    due_date=due_date,
                    processing_time=processing_time,
                    release_time=release_time,
                    success=False,
                    failure_reason=failure_reason,
                    selected_bay_id=None,
                    selected_bay_preference=None,
                    selected_orient_idx=None,
                    selected_x=None,
                    selected_y=None,
                    entry_time=None,
                    exit_time=None,
                    selected_entry_index=selected_result.selected_entry_index,
                    selected_entry_original_rank=(
                        selected_result.selected_entry_original_rank
                        if selected_result.selected_entry_original_rank is not None
                        else selected_result.selected_entry_index
                    ),
                    selected_entry_candidates=selected_result.selected_entry_candidates,
                    first_success_cp_rank=selected_result.first_success_cp_rank,
                    first_success_ep_rank=selected_result.first_success_ep_rank,
                    tardiness=None,
                    position_source=selected_result.position_source,
                    early_entry_limit=quality_entry_limit,
                    bays_early_tested=selected_result.tested_bays if selected_result.selected_level == "LEVEL1" else 0,
                    early_entries_tested=selected_result.entry_candidates_tested if selected_result.selected_level == "LEVEL1" else 0,
                    early_phase_calls=selected_result.feasibility_calls if selected_result.selected_level == "LEVEL1" else 0,
                    entered_tail_phase=selected_result.used_tail_entry,
                    tail_bays_tested=1 if selected_result.used_tail_entry else 0,
                    tail_entries_tested=1 if selected_result.used_tail_entry else 0,
                    tail_phase_calls=selected_result.feasibility_calls if selected_result.used_tail_entry else 0,
                    selected_phase=selected_result.selected_level,
                    selected_by_tail_jump=selected_result.used_tail_entry,
                    selected_bay_preference_rank=None,
                    middle_entries_skipped=0,
                    tail_tardiness=None,
                    tail_fallback_used=selected_result.used_tail_entry,
                    regular_search_failed_before_tail=(selected_result.selected_level == "LEVEL2"),
                    tested_bays=selected_result.tested_bays,
                    entry_candidates_generated=selected_result.entry_candidates_generated,
                    entry_candidates_tested=selected_result.entry_candidates_tested,
                    orientation_candidates_tested=selected_result.orientation_candidates_tested,
                    corner_points_generated=selected_result.corner_points_generated,
                    corner_points_tested=selected_result.corner_points_tested,
                    extreme_points_generated=selected_result.extreme_points_generated,
                    extreme_points_tested=selected_result.extreme_points_tested,
                    tested_position_candidates=selected_result.tested_position_candidates,
                    feasibility_calls=selected_result.feasibility_calls,
                    cp_budget_hits=selected_result.cp_budget_hits,
                    ep_budget_hits=selected_result.ep_budget_hits,
                    cp_candidates_skipped=selected_result.cp_candidates_skipped,
                    ep_candidates_skipped=selected_result.ep_candidates_skipped,
                    feasibility_calls_saved_estimate=selected_result.cp_candidates_skipped + selected_result.ep_candidates_skipped,
                    failure_stage_counts=selected_result.failure_stage_counts,
                    failure_reason_counts=selected_result.failure_reason_counts,
                    entry_attempts=selected_result.entry_attempts,
                    elapsed_seconds=block_elapsed_seconds,
                    selected_level=selected_result.selected_level,
                    selection_reason=selected_result.selection_reason,
                    level2_first_entry_before_sort=selected_result.level2_first_entry_before_sort,
                    level2_first_entry_after_sort=selected_result.level2_first_entry_after_sort,
                    level2_selected_entry_overlap_count=selected_result.level2_selected_entry_overlap_count,
                    level2_entry_sort_seconds=selected_result.level2_entry_sort_seconds,
                )
            )
            break

        selected_assignment = selected_result.assignment
        objective_delta = selected_result.objective_delta
        if objective_delta is None:
            objective_delta = compute_objective_delta(
                prob_info,
                state,
                AssignmentChange(
                    block_id=block_id,
                    old_assignment=None,
                    new_assignment=selected_assignment,
                ),
            )
        state.apply_change(
            AssignmentChange(
                block_id=block_id,
                old_assignment=None,
                new_assignment=selected_assignment,
            )
        )
        state.validate_internal_state()

        statistics["blocks_placed"] += 1
        tardiness = max(0.0, selected_assignment.exit_time - due_date)
        if tardiness > 0:
            statistics["tardy_block_count"] += 1
            statistics["total_tardiness"] += tardiness
        if selected_result.position_source == "CP":
            statistics["selected_cp_count"] += 1
        elif selected_result.position_source == "EP":
            statistics["selected_ep_count"] += 1
        if selected_result.selected_level == "LEVEL1":
            statistics["blocks_selected_in_level1"] += 1
        elif selected_result.selected_level == "LEVEL2":
            statistics["blocks_selected_in_level2"] += 1
        if selected_result.used_tail_entry:
            statistics["blocks_selected_with_tail_entry"] += 1
        statistics["maximum_entry_time"] = max(statistics["maximum_entry_time"], selected_assignment.entry_time)
        statistics["maximum_exit_time"] = max(statistics["maximum_exit_time"], selected_assignment.exit_time)

        block_diagnostics.append(
            BlockDiagnosticRecord(
                block_id=block_id,
                order_index=order_index,
                due_date=due_date,
                processing_time=processing_time,
                release_time=release_time,
                success=True,
                failure_reason=None,
                selected_bay_id=selected_assignment.bay_id,
                selected_bay_preference=_get_bay_preferences(block_data, block_id)[selected_assignment.bay_id],
                selected_orient_idx=selected_assignment.orient_idx,
                selected_x=selected_assignment.x,
                selected_y=selected_assignment.y,
                entry_time=selected_assignment.entry_time,
                exit_time=selected_assignment.exit_time,
                selected_entry_index=selected_result.selected_entry_index,
                selected_entry_original_rank=(
                    selected_result.selected_entry_original_rank
                    if selected_result.selected_entry_original_rank is not None
                    else selected_result.selected_entry_index
                ),
                selected_entry_candidates=selected_result.selected_entry_candidates,
                first_success_cp_rank=selected_result.first_success_cp_rank,
                first_success_ep_rank=selected_result.first_success_ep_rank,
                tardiness=tardiness,
                position_source=selected_result.position_source,
                early_entry_limit=quality_entry_limit,
                bays_early_tested=selected_result.tested_bays if selected_result.selected_level == "LEVEL1" else 0,
                early_entries_tested=selected_result.entry_candidates_tested if selected_result.selected_level == "LEVEL1" else 0,
                early_phase_calls=selected_result.feasibility_calls if selected_result.selected_level == "LEVEL1" else 0,
                entered_tail_phase=selected_result.used_tail_entry,
                tail_bays_tested=1 if selected_result.used_tail_entry else 0,
                tail_entries_tested=1 if selected_result.used_tail_entry else 0,
                tail_phase_calls=selected_result.feasibility_calls if selected_result.used_tail_entry else 0,
                selected_phase=selected_result.selected_level,
                selected_by_tail_jump=selected_result.used_tail_entry,
                selected_bay_preference_rank=bay_preference_rank_lookup[selected_assignment.bay_id],
                middle_entries_skipped=0,
                tail_tardiness=(tardiness if selected_result.used_tail_entry else None),
                tail_fallback_used=selected_result.used_tail_entry,
                regular_search_failed_before_tail=(selected_result.selected_level == "LEVEL2"),
                tested_bays=selected_result.tested_bays,
                entry_candidates_generated=selected_result.entry_candidates_generated,
                entry_candidates_tested=selected_result.entry_candidates_tested,
                orientation_candidates_tested=selected_result.orientation_candidates_tested,
                corner_points_generated=selected_result.corner_points_generated,
                corner_points_tested=selected_result.corner_points_tested,
                extreme_points_generated=selected_result.extreme_points_generated,
                extreme_points_tested=selected_result.extreme_points_tested,
                tested_position_candidates=selected_result.tested_position_candidates,
                feasibility_calls=selected_result.feasibility_calls,
                cp_budget_hits=selected_result.cp_budget_hits,
                ep_budget_hits=selected_result.ep_budget_hits,
                cp_candidates_skipped=selected_result.cp_candidates_skipped,
                ep_candidates_skipped=selected_result.ep_candidates_skipped,
                feasibility_calls_saved_estimate=selected_result.cp_candidates_skipped + selected_result.ep_candidates_skipped,
                failure_stage_counts=selected_result.failure_stage_counts,
                failure_reason_counts=selected_result.failure_reason_counts,
                entry_attempts=selected_result.entry_attempts,
                elapsed_seconds=block_elapsed_seconds,
                selected_level=selected_result.selected_level,
                selection_reason=selected_result.selection_reason,
                level2_first_entry_before_sort=selected_result.level2_first_entry_before_sort,
                level2_first_entry_after_sort=selected_result.level2_first_entry_after_sort,
                level2_selected_entry_overlap_count=selected_result.level2_selected_entry_overlap_count,
                level2_entry_sort_seconds=selected_result.level2_entry_sort_seconds,
            )
        )
        placement_records.append(
            PlacementRecord(
                block_id=block_id,
                order_index=order_index,
                due_date=due_date,
                processing_time=processing_time,
                release_time=release_time,
                selected_bay_id=selected_assignment.bay_id,
                selected_bay_preference=_get_bay_preferences(block_data, block_id)[selected_assignment.bay_id],
                selected_orient_idx=selected_assignment.orient_idx,
                selected_x=selected_assignment.x,
                selected_y=selected_assignment.y,
                entry_time=selected_assignment.entry_time,
                exit_time=selected_assignment.exit_time,
                tardiness=tardiness,
                position_source=selected_result.position_source or "UNKNOWN",
                objective_delta=objective_delta,
                tested_bays=selected_result.tested_bays,
                tested_time_candidates=selected_result.entry_candidates_tested,
                tested_position_candidates=selected_result.tested_position_candidates,
                feasibility_calls=selected_result.feasibility_calls,
                selected_entry_index=selected_result.selected_entry_index,
                selected_entry_original_rank=(
                    selected_result.selected_entry_original_rank
                    if selected_result.selected_entry_original_rank is not None
                    else selected_result.selected_entry_index
                ),
                first_success_cp_rank=selected_result.first_success_cp_rank,
                first_success_ep_rank=selected_result.first_success_ep_rank,
                cp_budget_hits=selected_result.cp_budget_hits,
                ep_budget_hits=selected_result.ep_budget_hits,
                cp_candidates_skipped=selected_result.cp_candidates_skipped,
                ep_candidates_skipped=selected_result.ep_candidates_skipped,
                early_entry_limit=quality_entry_limit,
                bays_early_tested=selected_result.tested_bays if selected_result.selected_level == "LEVEL1" else 0,
                early_entries_tested=selected_result.entry_candidates_tested if selected_result.selected_level == "LEVEL1" else 0,
                early_phase_calls=selected_result.feasibility_calls if selected_result.selected_level == "LEVEL1" else 0,
                entered_tail_phase=selected_result.used_tail_entry,
                tail_bays_tested=1 if selected_result.used_tail_entry else 0,
                tail_entries_tested=1 if selected_result.used_tail_entry else 0,
                tail_phase_calls=selected_result.feasibility_calls if selected_result.used_tail_entry else 0,
                selected_phase=selected_result.selected_level,
                selected_by_tail_jump=selected_result.used_tail_entry,
                selected_bay_preference_rank=bay_preference_rank_lookup[selected_assignment.bay_id],
                middle_entries_skipped=0,
                tail_tardiness=(tardiness if selected_result.used_tail_entry else None),
                tail_fallback_used=selected_result.used_tail_entry,
                regular_search_failed_before_tail=(selected_result.selected_level == "LEVEL2"),
                feasibility_calls_saved_estimate=selected_result.cp_candidates_skipped + selected_result.ep_candidates_skipped,
                elapsed_seconds=block_elapsed_seconds,
                selected_level=selected_result.selected_level,
                selection_reason=selected_result.selection_reason,
                level2_first_entry_before_sort=selected_result.level2_first_entry_before_sort,
                level2_first_entry_after_sort=selected_result.level2_first_entry_after_sort,
                level2_selected_entry_overlap_count=selected_result.level2_selected_entry_overlap_count,
                level2_entry_sort_seconds=selected_result.level2_entry_sort_seconds,
            )
        )

        if debug or verbose:
            print(
                f"[coarse] block={block_id:03d} level={selected_result.selected_level} "
                f"bay={selected_assignment.bay_id} entry={selected_assignment.entry_time} exit={selected_assignment.exit_time} "
                f"checked={selected_result.tested_position_candidates} elapsed={block_elapsed_seconds:.3f}s "
                f"reason={selected_result.selection_reason}"
            )

    objective_value = compute_objective_value(prob_info, state)
    runtime_seconds = time.perf_counter() - start_time
    success = (
        not timed_out
        and failure_reason is None
        and len(state.assignments) == len(prob_info["blocks"])
        and objective_value.is_complete is True
    )
    return InitialConstructionResult(
        success=success,
        state=state,
        failed_block_id=failed_block_id,
        placed_block_count=len(state.assignments),
        total_block_count=len(prob_info["blocks"]),
        runtime_seconds=runtime_seconds,
        timed_out=timed_out,
        failure_reason=failure_reason,
        block_order=block_order,
        placement_records=tuple(placement_records),
        block_diagnostics=tuple(block_diagnostics),
        statistics=_finalize_statistics(statistics),
        objective_value=objective_value,
    )
