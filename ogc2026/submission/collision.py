"""Thin wrappers around the official feasibility utilities."""

from __future__ import annotations

from dataclasses import dataclass
import time

try:
    from .initial_solution import Assignment, SolutionState
    from .utils import Bay, Block, check_collisions, check_entry, check_exit, check_feasibility
except ImportError:  # pragma: no cover - used by Algorithm Tester folder import
    from initial_solution import Assignment, SolutionState
    from utils import Bay, Block, check_collisions, check_entry, check_exit, check_feasibility


@dataclass(frozen=True, slots=True)
class CandidateFeasibilityResult:
    """Result of first-stage candidate feasibility evaluation."""

    feasible: bool
    stage: str
    reason: str | None
    overlapping_block_ids: tuple[int, ...]
    collision_block_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class MandatoryCraneFeasibilityResult:
    """Result of mandatory-presence crane feasibility evaluation."""

    feasible: bool
    stage: str
    reason: str | None
    static_result: CandidateFeasibilityResult
    entry_present_block_ids: tuple[int, ...]
    exit_present_block_ids: tuple[int, ...]
    entry_obstruction_block_ids: tuple[int, ...]
    exit_obstruction_block_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class EventTimeOrderResult:
    """Feasibility result for one bay and one event time."""

    feasible: bool
    stage: str
    reason: str | None
    bay_id: int
    event_time: int
    continuing_block_ids: tuple[int, ...]
    exit_block_ids: tuple[int, ...]
    entry_block_ids: tuple[int, ...]
    exit_order: tuple[int, ...]
    entry_order: tuple[int, ...]
    failed_exit_block_ids: tuple[int, ...]
    failed_entry_block_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _EventOrderContext:
    """Reusable per-candidate event-order context shared across event times."""

    bay_id: int
    local_assignments: dict[int, Assignment]
    bay: Bay
    block_cache: dict[int, Block]


@dataclass(frozen=True, slots=True)
class FinalCandidateFeasibilityResult:
    """Final candidate-feasibility result across all relevant event times."""

    feasible: bool
    stage: str
    reason: str | None
    candidate: Assignment
    static_result: CandidateFeasibilityResult
    mandatory_result: MandatoryCraneFeasibilityResult
    relevant_event_times: tuple[int, ...]
    checked_event_times: tuple[int, ...]
    event_results: tuple[EventTimeOrderResult, ...]
    failed_event_time: int | None
    failed_event_stage: str | None


_ACTIVE_FEASIBILITY_DIAGNOSTICS: dict[str, float | int] | None = None
_LOCAL_BBOX_CACHE: dict[tuple[int, int, int], tuple[float, float, float, float]] = {}


def set_feasibility_diagnostics(diagnostics: dict[str, float | int] | None) -> None:
    """Register one mutable diagnostics dictionary for feasibility timing."""
    global _ACTIVE_FEASIBILITY_DIAGNOSTICS
    _ACTIVE_FEASIBILITY_DIAGNOSTICS = diagnostics


def _diag_add(name: str, value: float | int) -> None:
    """Accumulate one diagnostic value when profiling is active."""
    if _ACTIVE_FEASIBILITY_DIAGNOSTICS is None:
        return
    _ACTIVE_FEASIBILITY_DIAGNOSTICS[name] = _ACTIVE_FEASIBILITY_DIAGNOSTICS.get(name, 0) + value


def _result(
    feasible: bool,
    stage: str,
    reason: str | None = None,
    overlapping_block_ids: tuple[int, ...] = (),
    collision_block_ids: tuple[int, ...] = (),
) -> CandidateFeasibilityResult:
    """Build a normalized candidate-feasibility result."""
    return CandidateFeasibilityResult(
        feasible=feasible,
        stage=stage,
        reason=reason,
        overlapping_block_ids=tuple(sorted(overlapping_block_ids)),
        collision_block_ids=tuple(sorted(collision_block_ids)),
    )


def _is_plain_int(value) -> bool:
    """Return True only for plain int values, excluding bool."""
    return type(value) is int


def _bb_overlap(
    bbox_a: tuple[float, float, float, float],
    bbox_b: tuple[float, float, float, float],
) -> bool:
    """Return True when two axis-aligned bounding boxes overlap in their interior."""
    return (
        bbox_a[0] < bbox_b[2]
        and bbox_b[0] < bbox_a[2]
        and bbox_a[1] < bbox_b[3]
        and bbox_b[1] < bbox_a[3]
    )


def _get_local_bbox(prob_info: dict, block_id: int, orient_idx: int) -> tuple[float, float, float, float]:
    """Return the cached local bbox of one block orientation using all layer vertices."""
    cache_key = (id(prob_info), block_id, orient_idx)
    cached = _LOCAL_BBOX_CACHE.get(cache_key)
    if cached is not None:
        return cached

    shape = prob_info["blocks"][block_id]["shape"]
    if not 0 <= orient_idx < len(shape):
        raise ValueError(f"orient_idx {orient_idx} is out of range for block_id {block_id}")

    verts = [vert for layer in shape[orient_idx]["layers"] for vert in layer]
    if not verts:
        raise ValueError(f"block_id {block_id}, orient_idx {orient_idx} has no vertices")

    xs = [float(vert[0]) for vert in verts]
    ys = [float(vert[1]) for vert in verts]
    bbox = (min(xs), min(ys), max(xs), max(ys))
    _LOCAL_BBOX_CACHE[cache_key] = bbox
    return bbox


def _get_world_bbox(prob_info: dict, assignment: Assignment) -> tuple[float, float, float, float]:
    """Translate one cached local bbox into bay coordinates for the assignment."""
    min_x, min_y, max_x, max_y = _get_local_bbox(prob_info, assignment.block_id, assignment.orient_idx)
    return (
        assignment.x + min_x,
        assignment.y + min_y,
        assignment.x + max_x,
        assignment.y + max_y,
    )


def _final_result(
    feasible: bool,
    stage: str,
    candidate: Assignment,
    static_result: CandidateFeasibilityResult,
    mandatory_result: MandatoryCraneFeasibilityResult,
    reason: str | None = None,
    relevant_event_times: tuple[int, ...] = (),
    checked_event_times: tuple[int, ...] = (),
    event_results: tuple[EventTimeOrderResult, ...] = (),
    failed_event_time: int | None = None,
    failed_event_stage: str | None = None,
) -> FinalCandidateFeasibilityResult:
    """Build a normalized final candidate-feasibility result."""
    return FinalCandidateFeasibilityResult(
        feasible=feasible,
        stage=stage,
        reason=reason,
        candidate=candidate,
        static_result=static_result,
        mandatory_result=mandatory_result,
        relevant_event_times=tuple(sorted(set(relevant_event_times))),
        checked_event_times=tuple(checked_event_times),
        event_results=tuple(event_results),
        failed_event_time=failed_event_time,
        failed_event_stage=failed_event_stage,
    )


def _event_time_result(
    feasible: bool,
    stage: str,
    bay_id: int,
    event_time: int,
    reason: str | None = None,
    continuing_block_ids: tuple[int, ...] = (),
    exit_block_ids: tuple[int, ...] = (),
    entry_block_ids: tuple[int, ...] = (),
    exit_order: tuple[int, ...] = (),
    entry_order: tuple[int, ...] = (),
    failed_exit_block_ids: tuple[int, ...] = (),
    failed_entry_block_ids: tuple[int, ...] = (),
) -> EventTimeOrderResult:
    """Build a normalized event-time order result."""
    return EventTimeOrderResult(
        feasible=feasible,
        stage=stage,
        reason=reason,
        bay_id=bay_id,
        event_time=event_time,
        continuing_block_ids=tuple(sorted(set(continuing_block_ids))),
        exit_block_ids=tuple(sorted(set(exit_block_ids))),
        entry_block_ids=tuple(sorted(set(entry_block_ids))),
        exit_order=tuple(exit_order),
        entry_order=tuple(entry_order),
        failed_exit_block_ids=tuple(sorted(set(failed_exit_block_ids))),
        failed_entry_block_ids=tuple(sorted(set(failed_entry_block_ids))),
    )


def _mandatory_result(
    feasible: bool,
    stage: str,
    static_result: CandidateFeasibilityResult,
    reason: str | None = None,
    entry_present_block_ids: tuple[int, ...] = (),
    exit_present_block_ids: tuple[int, ...] = (),
    entry_obstruction_block_ids: tuple[int, ...] = (),
    exit_obstruction_block_ids: tuple[int, ...] = (),
) -> MandatoryCraneFeasibilityResult:
    """Build a normalized mandatory-crane feasibility result."""
    return MandatoryCraneFeasibilityResult(
        feasible=feasible,
        stage=stage,
        reason=reason,
        static_result=static_result,
        entry_present_block_ids=tuple(sorted(set(entry_present_block_ids))),
        exit_present_block_ids=tuple(sorted(set(exit_present_block_ids))),
        entry_obstruction_block_ids=tuple(sorted(set(entry_obstruction_block_ids))),
        exit_obstruction_block_ids=tuple(sorted(set(exit_obstruction_block_ids))),
    )


def _validate_candidate_assignment(prob_info: dict, candidate) -> CandidateFeasibilityResult | None:
    """Validate candidate structure and index ranges."""
    if not isinstance(candidate, Assignment):
        return _result(False, "INVALID_ASSIGNMENT", "candidate must be an Assignment instance")

    if not _is_plain_int(candidate.block_id):
        return _result(False, "INVALID_ASSIGNMENT", "candidate.block_id must be a plain int")
    if not _is_plain_int(candidate.bay_id):
        return _result(False, "INVALID_ASSIGNMENT", "candidate.bay_id must be a plain int")
    if not _is_plain_int(candidate.orient_idx):
        return _result(False, "INVALID_ASSIGNMENT", "candidate.orient_idx must be a plain int")
    if not _is_plain_int(candidate.x):
        return _result(False, "INVALID_ASSIGNMENT", "candidate.x must be a plain int")
    if not _is_plain_int(candidate.y):
        return _result(False, "INVALID_ASSIGNMENT", "candidate.y must be a plain int")
    if not _is_plain_int(candidate.entry_time):
        return _result(False, "INVALID_ASSIGNMENT", "candidate.entry_time must be a plain int")
    if not _is_plain_int(candidate.exit_time):
        return _result(False, "INVALID_ASSIGNMENT", "candidate.exit_time must be a plain int")

    blocks = prob_info.get("blocks")
    bays = prob_info.get("bays")
    if not isinstance(blocks, list) or not isinstance(bays, list):
        return _result(False, "INVALID_ASSIGNMENT", "prob_info must contain list fields 'blocks' and 'bays'")

    if not 0 <= candidate.block_id < len(blocks):
        return _result(False, "INVALID_ASSIGNMENT", f"block_id {candidate.block_id} is out of range")
    if not 0 <= candidate.bay_id < len(bays):
        return _result(False, "INVALID_ASSIGNMENT", f"bay_id {candidate.bay_id} is out of range")

    shape = blocks[candidate.block_id].get("shape")
    if not isinstance(shape, list):
        return _result(False, "INVALID_ASSIGNMENT", "candidate block shape must be a list")
    if not 0 <= candidate.orient_idx < len(shape):
        return _result(False, "INVALID_ASSIGNMENT", f"orient_idx {candidate.orient_idx} is out of range")
    if candidate.entry_time >= candidate.exit_time:
        return _result(False, "INVALID_ASSIGNMENT", "entry_time must be smaller than exit_time")

    return None


def _validate_time_constraints(prob_info: dict, candidate: Assignment) -> CandidateFeasibilityResult | None:
    """Validate release time and minimum processing-time stay."""
    block_data = prob_info["blocks"][candidate.block_id]
    release_time = block_data.get("release_time")
    processing_time = block_data.get("processing_time")

    if not _is_plain_int(release_time):
        return _result(False, "TIME_CONSTRAINT", "release_time must be a plain int")
    if not _is_plain_int(processing_time):
        return _result(False, "TIME_CONSTRAINT", "processing_time must be a plain int")

    if candidate.entry_time < release_time:
        return _result(
            False,
            "TIME_CONSTRAINT",
            f"entry_time {candidate.entry_time} is earlier than release_time {release_time}",
        )
    if candidate.exit_time < candidate.entry_time + processing_time:
        return _result(
            False,
            "TIME_CONSTRAINT",
            (
                f"exit_time {candidate.exit_time} is earlier than "
                f"entry_time + processing_time ({candidate.entry_time + processing_time})"
            ),
        )

    return None


def _validate_state_compatibility(prob_info: dict, state) -> None:
    """Validate that state is a compatible SolutionState."""
    if not isinstance(state, SolutionState):
        raise TypeError(f"state must be a SolutionState, got {type(state).__name__}")
    if len(state.prob_info.get("blocks", [])) != len(prob_info.get("blocks", [])):
        raise ValueError("state.prob_info has a different number of blocks")
    if len(state.prob_info.get("bays", [])) != len(prob_info.get("bays", [])):
        raise ValueError("state.prob_info has a different number of bays")


def _create_block_from_assignment(prob_info: dict, assignment: Assignment) -> Block:
    """Build an official Block object from one Assignment."""
    return create_placed_block(
        block_id=assignment.block_id,
        x=assignment.x,
        y=assignment.y,
        orient_idx=assignment.orient_idx,
        prob_info=prob_info,
    )


def _get_definitely_present_block_ids(
    state: SolutionState,
    bay_id: int,
    time: int,
    exclude_block_id: int | None = None,
) -> tuple[int, ...]:
    """
    Return block ids that are guaranteed to be present in one bay at one time.

    Presence rule:
    assignment.entry_time < time < assignment.exit_time
    """
    if not _is_plain_int(bay_id):
        raise TypeError("bay_id must be a plain int")
    if not _is_plain_int(time):
        raise TypeError("time must be a plain int")
    if exclude_block_id is not None and not _is_plain_int(exclude_block_id):
        raise TypeError("exclude_block_id must be a plain int or None")

    block_ids: list[int] = []
    for block_id in state.get_blocks_in_bay(bay_id):
        if exclude_block_id is not None and block_id == exclude_block_id:
            continue
        assignment = state.get_assignment(block_id)
        if assignment is None:
            raise ValueError(f"State is missing assignment data for block_id {block_id}")
        if assignment.entry_time < time < assignment.exit_time:
            block_ids.append(block_id)

    return tuple(sorted(block_ids))


def _create_blocks_from_ids(
    prob_info: dict,
    state: SolutionState,
    block_ids: tuple[int, ...],
) -> list[Block]:
    """Create official Block objects from state assignments for the given block ids."""
    blocks: list[Block] = []
    for block_id in block_ids:
        assignment = state.get_assignment(block_id)
        if assignment is None:
            raise ValueError(f"State is missing assignment data for block_id {block_id}")
        blocks.append(_create_block_from_assignment(prob_info, assignment))
    return blocks


def _extract_obstruction_block_ids(obstructions, ignored_block_id: int | None = None) -> tuple[int, ...]:
    """Extract sorted unique obstructing block ids from official obstruction results."""
    block_ids: set[int] = set()
    for obstruction in obstructions:
        block_id = obstruction.existing_block.block_id
        if ignored_block_id is not None and block_id == ignored_block_id:
            continue
        block_ids.add(block_id)
    return tuple(sorted(block_ids))


def _get_candidate_relevant_event_times(
    state: SolutionState,
    candidate: Assignment,
) -> tuple[int, ...]:
    """
    Collect sorted unique event times relevant to the candidate's dwell interval.

    Included times:
    - candidate.entry_time
    - candidate.exit_time
    - entry/exit times of existing blocks in candidate.bay_id that satisfy
      candidate.entry_time <= time <= candidate.exit_time

    The current assignment of candidate.block_id is excluded so a re-placement
    is evaluated against the new candidate assignment only.
    """
    assignments, _, _, _ = state.get_bay_event_summary(candidate.bay_id)
    return _collect_candidate_relevant_event_times(assignments, candidate)


def _collect_candidate_relevant_event_times(
    assignments: tuple[Assignment, ...] | list[Assignment] | dict[int, Assignment],
    candidate: Assignment,
) -> tuple[int, ...]:
    """Collect relevant event times from an existing bay assignment snapshot."""
    if isinstance(assignments, dict):
        assignment_iter = assignments.values()
    else:
        assignment_iter = assignments

    event_times = {candidate.entry_time, candidate.exit_time}
    for assignment in assignment_iter:
        if assignment.block_id == candidate.block_id:
            continue
        if candidate.entry_time <= assignment.entry_time <= candidate.exit_time:
            event_times.add(assignment.entry_time)
        if candidate.entry_time <= assignment.exit_time <= candidate.exit_time:
            event_times.add(assignment.exit_time)

    return tuple(sorted(event_times))


def _build_local_bay_assignments(
    state: SolutionState,
    bay_id: int,
    candidate: Assignment | None = None,
) -> dict[int, Assignment]:
    """
    Build a local bay assignment mapping without mutating SolutionState.

    If candidate is provided, the current assignment of candidate.block_id is
    removed from the local view first, then the candidate assignment is added
    only when its bay_id matches the requested bay.
    """
    local_assignments: dict[int, Assignment] = {}
    excluded_block_id = candidate.block_id if candidate is not None else None

    for block_id in state.get_blocks_in_bay(bay_id):
        if excluded_block_id is not None and block_id == excluded_block_id:
            continue
        assignment = state.get_assignment(block_id)
        if assignment is None:
            raise ValueError(f"State is missing assignment data for block_id {block_id}")
        local_assignments[block_id] = assignment

    if candidate is not None and candidate.bay_id == bay_id:
        local_assignments[candidate.block_id] = candidate

    return local_assignments


def _classify_assignments_at_time(
    local_assignments: dict[int, Assignment],
    event_time: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Classify local assignments into continuing, exiting, and entering at one time."""
    continuing: list[int] = []
    exiting: list[int] = []
    entering: list[int] = []

    for block_id, assignment in local_assignments.items():
        if assignment.entry_time < event_time < assignment.exit_time:
            continuing.append(block_id)
        elif assignment.entry_time < event_time and assignment.exit_time == event_time:
            exiting.append(block_id)
        elif assignment.entry_time == event_time and event_time < assignment.exit_time:
            entering.append(block_id)

    return tuple(sorted(continuing)), tuple(sorted(exiting)), tuple(sorted(entering))


def _build_block_cache(
    prob_info: dict,
    assignments_by_id: dict[int, Assignment],
) -> dict[int, Block]:
    """Create official Block objects once for a local assignment set."""
    return {
        block_id: _create_block_from_assignment(prob_info, assignment)
        for block_id, assignment in assignments_by_id.items()
    }


def _build_event_order_context(
    prob_info: dict,
    state: SolutionState,
    bay_id: int,
    candidate: Assignment | None = None,
) -> _EventOrderContext:
    """Build one reusable event-order context for a candidate in one bay."""
    local_assignments = _build_local_bay_assignments(state, bay_id, candidate=candidate)
    return _EventOrderContext(
        bay_id=bay_id,
        local_assignments=local_assignments,
        bay=create_bay(prob_info["bays"][bay_id], bay_id=bay_id),
        block_cache=_build_block_cache(prob_info, local_assignments),
    )


def _find_exit_order(
    bay: Bay,
    continuing_block_ids: tuple[int, ...],
    exit_block_ids: tuple[int, ...],
    block_cache: dict[int, Block],
) -> tuple[tuple[int, ...] | None, tuple[int, ...]]:
    """
    Find one feasible EXIT order by backtracking.

    Returns (order, failed_ids). If no order exists, order is None and
    failed_ids describes the remaining EXIT blocks at the failed root state.
    """
    continuing_set = frozenset(continuing_block_ids)
    memo: dict[tuple[int, ...], tuple[tuple[int, ...] | None, tuple[int, ...]]] = {}

    def search(remaining: tuple[int, ...]) -> tuple[tuple[int, ...] | None, tuple[int, ...]]:
        if not remaining:
            return (), ()
        if remaining in memo:
            return memo[remaining]

        remaining_set = frozenset(remaining)
        present_ids = continuing_set | remaining_set
        failed_choices: list[int] = []

        for block_id in remaining:
            existing_ids = tuple(sorted(present_ids - {block_id}))
            existing_blocks = [block_cache[existing_id] for existing_id in existing_ids]
            obstructions = check_exit(bay, existing_blocks, block_cache[block_id])
            if obstructions:
                failed_choices.append(block_id)
                continue

            next_remaining = tuple(x for x in remaining if x != block_id)
            suffix_order, _ = search(next_remaining)
            if suffix_order is not None:
                result = ((block_id,) + suffix_order, ())
                memo[remaining] = result
                return result
            failed_choices.append(block_id)

        result = (None, tuple(sorted(set(failed_choices))) or remaining)
        memo[remaining] = result
        return result

    return search(tuple(sorted(exit_block_ids)))


def _find_entry_order(
    bay: Bay,
    continuing_block_ids: tuple[int, ...],
    entry_block_ids: tuple[int, ...],
    block_cache: dict[int, Block],
) -> tuple[tuple[int, ...] | None, tuple[int, ...]]:
    """
    Find one feasible ENTRY order by backtracking.

    Returns (order, failed_ids). If no order exists, order is None and
    failed_ids describes the remaining ENTRY blocks at the failed root state.
    """
    continuing_set = frozenset(continuing_block_ids)
    entry_set = frozenset(entry_block_ids)
    memo: dict[tuple[int, ...], tuple[tuple[int, ...] | None, tuple[int, ...]]] = {}

    def search(remaining: tuple[int, ...]) -> tuple[tuple[int, ...] | None, tuple[int, ...]]:
        if not remaining:
            return (), ()
        if remaining in memo:
            return memo[remaining]

        remaining_set = frozenset(remaining)
        inserted_set = entry_set - remaining_set
        present_ids = continuing_set | inserted_set
        failed_choices: list[int] = []

        for block_id in remaining:
            existing_blocks = [block_cache[existing_id] for existing_id in sorted(present_ids)]
            obstructions = check_entry(bay, existing_blocks, block_cache[block_id])
            if obstructions:
                failed_choices.append(block_id)
                continue

            next_remaining = tuple(x for x in remaining if x != block_id)
            suffix_order, _ = search(next_remaining)
            if suffix_order is not None:
                result = ((block_id,) + suffix_order, ())
                memo[remaining] = result
                return result
            failed_choices.append(block_id)

        result = (None, tuple(sorted(set(failed_choices))) or remaining)
        memo[remaining] = result
        return result

    return search(tuple(sorted(entry_block_ids)))


def evaluate_event_time_order(
    prob_info: dict,
    state: SolutionState,
    bay_id: int,
    event_time: int,
    candidate: Assignment | None = None,
    *,
    event_context: _EventOrderContext | None = None,
) -> EventTimeOrderResult:
    """
    Find one feasible EXIT-then-ENTRY execution order at one bay and one time.

    This function only checks a single event time. It does not inspect the
    full dwell interval of a candidate or connect to overall candidate
    feasibility yet.
    """
    try:
        _validate_state_compatibility(prob_info, state)
        if not _is_plain_int(bay_id):
            return _event_time_result(False, "INVALID_INPUT", bay_id=-1, event_time=event_time, reason="bay_id must be a plain int")
        if not _is_plain_int(event_time):
            return _event_time_result(False, "INVALID_INPUT", bay_id=bay_id, event_time=-1, reason="event_time must be a plain int")
        if not 0 <= bay_id < len(prob_info.get("bays", [])):
            return _event_time_result(False, "INVALID_INPUT", bay_id=bay_id, event_time=event_time, reason=f"bay_id {bay_id} is out of range")
        if candidate is not None:
            invalid_candidate = _validate_candidate_assignment(prob_info, candidate)
            if invalid_candidate is not None:
                return _event_time_result(
                    False,
                    "INVALID_INPUT",
                    bay_id=bay_id,
                    event_time=event_time,
                    reason=invalid_candidate.reason,
                )
    except (TypeError, ValueError) as exc:
        return _event_time_result(
            False,
            "INVALID_INPUT",
            bay_id=bay_id if _is_plain_int(bay_id) else -1,
            event_time=event_time if _is_plain_int(event_time) else -1,
            reason=str(exc),
        )

    if event_context is None:
        event_context = _build_event_order_context(prob_info, state, bay_id, candidate=candidate)
    elif event_context.bay_id != bay_id:
        raise ValueError(f"event_context bay_id {event_context.bay_id} does not match requested bay_id {bay_id}")

    local_assignments = event_context.local_assignments
    continuing_block_ids, exit_block_ids, entry_block_ids = _classify_assignments_at_time(
        local_assignments,
        event_time,
    )
    bay = event_context.bay
    block_cache = event_context.block_cache

    exit_order, failed_exit_block_ids = _find_exit_order(
        bay=bay,
        continuing_block_ids=continuing_block_ids,
        exit_block_ids=exit_block_ids,
        block_cache=block_cache,
    )
    if exit_order is None:
        return _event_time_result(
            False,
            "EXIT_ORDER_INFEASIBLE",
            bay_id=bay_id,
            event_time=event_time,
            reason="no feasible EXIT order exists at this event time",
            continuing_block_ids=continuing_block_ids,
            exit_block_ids=exit_block_ids,
            entry_block_ids=entry_block_ids,
            failed_exit_block_ids=failed_exit_block_ids,
        )

    entry_order, failed_entry_block_ids = _find_entry_order(
        bay=bay,
        continuing_block_ids=continuing_block_ids,
        entry_block_ids=entry_block_ids,
        block_cache=block_cache,
    )
    if entry_order is None:
        return _event_time_result(
            False,
            "ENTRY_ORDER_INFEASIBLE",
            bay_id=bay_id,
            event_time=event_time,
            reason="no feasible ENTRY order exists after completing all EXIT operations",
            continuing_block_ids=continuing_block_ids,
            exit_block_ids=exit_block_ids,
            entry_block_ids=entry_block_ids,
            exit_order=exit_order,
            failed_entry_block_ids=failed_entry_block_ids,
        )

    return _event_time_result(
        True,
        "PASS",
        bay_id=bay_id,
        event_time=event_time,
        continuing_block_ids=continuing_block_ids,
        exit_block_ids=exit_block_ids,
        entry_block_ids=entry_block_ids,
        exit_order=exit_order,
        entry_order=entry_order,
    )


def evaluate_static_candidate_feasibility(
    prob_info: dict,
    state: SolutionState,
    candidate: Assignment,
) -> CandidateFeasibilityResult:
    """
    Evaluate first-stage feasibility for one candidate.

    Checked stages:
    1. Assignment and index validity
    2. Release and processing-time constraints
    3. Official bay-boundary geometry
    4. Same-bay time-overlap lookup
    5. Candidate-existing pairwise static polygon collisions
    """
    _validate_state_compatibility(prob_info, state)

    invalid_result = _validate_candidate_assignment(prob_info, candidate)
    if invalid_result is not None:
        return invalid_result

    time_result = _validate_time_constraints(prob_info, candidate)
    if time_result is not None:
        return time_result

    bay = create_bay(prob_info["bays"][candidate.bay_id], bay_id=candidate.bay_id)
    candidate_block = _create_block_from_assignment(prob_info, candidate)

    if not bay.contains_block(candidate_block):
        return _result(False, "BAY_BOUNDARY", "candidate block is outside the bay boundary")

    overlapping_block_ids = tuple(
        state.get_time_overlapping_blocks(
            bay_id=candidate.bay_id,
            entry_time=candidate.entry_time,
            exit_time=candidate.exit_time,
            exclude_block_id=candidate.block_id,
        )
    )
    if not overlapping_block_ids:
        return _result(True, "PASS", overlapping_block_ids=())

    candidate_bbox = candidate_block.bounding_rect()
    for existing_block_id in overlapping_block_ids:
        existing_assignment = state.get_assignment(existing_block_id)
        if existing_assignment is None:
            raise ValueError(f"State is missing assignment data for overlapping block_id {existing_block_id}")

        if not _bb_overlap(candidate_bbox, _get_world_bbox(prob_info, existing_assignment)):
            continue

        existing_block = _create_block_from_assignment(prob_info, existing_assignment)
        collisions = check_collisions(bay, [existing_block, candidate_block])
        if collisions:
            return _result(
                False,
                "STATIC_COLLISION",
                "candidate statically collides with overlapping block(s)",
                overlapping_block_ids=overlapping_block_ids,
                collision_block_ids=(existing_block_id,),
            )

    return _result(True, "PASS", overlapping_block_ids=overlapping_block_ids)


def evaluate_mandatory_crane_feasibility(
    prob_info: dict,
    state: SolutionState,
    candidate: Assignment,
) -> MandatoryCraneFeasibilityResult:
    """
    Evaluate candidate feasibility against blocks that are definitely present.

    This adds official ENTRY/EXIT crane checks on top of static feasibility,
    using only blocks that satisfy strict presence at the candidate entry/exit
    times regardless of same-time operation ordering.
    """
    static_start = time.perf_counter()
    static_result = evaluate_static_candidate_feasibility(prob_info, state, candidate)
    _diag_add("static_collision_seconds", time.perf_counter() - static_start)
    if not static_result.feasible:
        return _mandatory_result(
            feasible=False,
            stage="STATIC_FEASIBILITY",
            reason="candidate failed static feasibility",
            static_result=static_result,
        )

    mandatory_start = time.perf_counter()
    bay = create_bay(prob_info["bays"][candidate.bay_id], bay_id=candidate.bay_id)
    candidate_block = _create_block_from_assignment(prob_info, candidate)

    entry_present_block_ids = _get_definitely_present_block_ids(
        state=state,
        bay_id=candidate.bay_id,
        time=candidate.entry_time,
        exclude_block_id=candidate.block_id,
    )
    entry_blocks = _create_blocks_from_ids(prob_info, state, entry_present_block_ids)
    entry_obstructions = check_entry(bay, entry_blocks, candidate_block)
    entry_obstruction_block_ids = _extract_obstruction_block_ids(
        entry_obstructions,
        ignored_block_id=candidate.block_id,
    )
    if entry_obstruction_block_ids:
        result = _mandatory_result(
            feasible=False,
            stage="ENTRY_OBSTRUCTION",
            reason="candidate entry is obstructed by definitely present block(s)",
            static_result=static_result,
            entry_present_block_ids=entry_present_block_ids,
            entry_obstruction_block_ids=entry_obstruction_block_ids,
        )
        _diag_add("mandatory_crane_seconds", time.perf_counter() - mandatory_start)
        return result

    exit_present_block_ids = _get_definitely_present_block_ids(
        state=state,
        bay_id=candidate.bay_id,
        time=candidate.exit_time,
        exclude_block_id=candidate.block_id,
    )
    exit_blocks = _create_blocks_from_ids(prob_info, state, exit_present_block_ids)
    exit_obstructions = check_exit(bay, exit_blocks, candidate_block)
    exit_obstruction_block_ids = _extract_obstruction_block_ids(
        exit_obstructions,
        ignored_block_id=candidate.block_id,
    )
    if exit_obstruction_block_ids:
        result = _mandatory_result(
            feasible=False,
            stage="EXIT_OBSTRUCTION",
            reason="candidate exit is obstructed by definitely present block(s)",
            static_result=static_result,
            entry_present_block_ids=entry_present_block_ids,
            exit_present_block_ids=exit_present_block_ids,
            exit_obstruction_block_ids=exit_obstruction_block_ids,
        )
        _diag_add("mandatory_crane_seconds", time.perf_counter() - mandatory_start)
        return result

    result = _mandatory_result(
        feasible=True,
        stage="PASS",
        static_result=static_result,
        entry_present_block_ids=entry_present_block_ids,
        exit_present_block_ids=exit_present_block_ids,
    )
    _diag_add("mandatory_crane_seconds", time.perf_counter() - mandatory_start)
    return result


def evaluate_final_candidate_feasibility(
    prob_info: dict,
    state: SolutionState,
    candidate: Assignment,
) -> FinalCandidateFeasibilityResult:
    """
    Evaluate final candidate feasibility over all relevant event times.

    The candidate is checked only in its target bay. When candidate.block_id
    already exists in the current state, this function assumes the current
    state is already feasible and does not re-check the old bay after removing
    the old assignment. The local replacement behavior for the target bay is
    delegated to evaluate_event_time_order().
    """
    mandatory_result = evaluate_mandatory_crane_feasibility(prob_info, state, candidate)
    static_result = mandatory_result.static_result

    if not static_result.feasible:
        return _final_result(
            feasible=False,
            stage="STATIC_FEASIBILITY",
            reason="candidate failed static feasibility",
            candidate=candidate,
            static_result=static_result,
            mandatory_result=mandatory_result,
        )

    if not mandatory_result.feasible:
        return _final_result(
            feasible=False,
            stage="MANDATORY_CRANE",
            reason="candidate failed mandatory crane feasibility",
            candidate=candidate,
            static_result=static_result,
            mandatory_result=mandatory_result,
        )

    event_context = _build_event_order_context(prob_info, state, candidate.bay_id, candidate=candidate)
    relevant_event_times = _collect_candidate_relevant_event_times(event_context.local_assignments, candidate)
    checked_event_times: list[int] = []
    event_results: list[EventTimeOrderResult] = []

    for event_time in relevant_event_times:
        event_start = time.perf_counter()
        event_result = evaluate_event_time_order(
            prob_info=prob_info,
            state=state,
            bay_id=candidate.bay_id,
            event_time=event_time,
            candidate=candidate,
            event_context=event_context,
        )
        _diag_add("event_time_order_seconds", time.perf_counter() - event_start)
        checked_event_times.append(event_time)
        event_results.append(event_result)

        if not event_result.feasible:
            return _final_result(
                feasible=False,
                stage="EVENT_TIME_ORDER",
                reason="candidate failed event-time ordering feasibility",
                candidate=candidate,
                static_result=static_result,
                mandatory_result=mandatory_result,
                relevant_event_times=relevant_event_times,
                checked_event_times=tuple(checked_event_times),
                event_results=tuple(event_results),
                failed_event_time=event_time,
                failed_event_stage=event_result.stage,
            )

    return _final_result(
        feasible=True,
        stage="PASS",
        candidate=candidate,
        static_result=static_result,
        mandatory_result=mandatory_result,
        relevant_event_times=relevant_event_times,
        checked_event_times=tuple(checked_event_times),
        event_results=tuple(event_results),
    )


def create_bay(bay_data, bay_id=0):
    """
    Create an official Bay object from instance data.

    Parameters
    ----------
    bay_data : dict | Bay
        One bay entry from prob_info["bays"] or an existing Bay object.
    bay_id : int
        Bay index used when bay_data is a dict.
    """
    if isinstance(bay_data, Bay):
        return bay_data
    return Bay.from_dict(bay_data, idx=bay_id)


def create_placed_block(block_id, x, y, orient_idx, block_data=None, prob_info=None):
    """
    Create an official Block object for a candidate placement.

    Parameters
    ----------
    block_id : int
        Index of the block in prob_info["blocks"].
    x, y : int | float
        Placement coordinates in bay coordinates.
    orient_idx : int
        Orientation index inside the block's shape list.
    block_data : dict | None
        Direct block data. If omitted, prob_info must be supplied.
    prob_info : dict | None
        Full problem instance used to look up block_data when needed.
    """
    if block_data is None:
        if prob_info is None:
            raise ValueError("Either block_data or prob_info must be provided.")
        block_data = prob_info["blocks"][block_id]
    return Block(
        block_id=block_id,
        block_data=block_data,
        x=int(x),
        y=int(y),
        orient_idx=int(orient_idx),
    )


def has_spatial_collision(bay, placed_blocks, candidate_block=None):
    """
    Check spatial overlap using the official check_collisions function.

    Parameters
    ----------
    bay : Bay
        Official bay object.
    placed_blocks : list[Block]
        Blocks already present in the bay.
    candidate_block : Block | None
        Optional new block to test against the placed blocks.

    Returns
    -------
    bool
        True if an overlap is detected under the official collision checker.
    """
    blocks = list(placed_blocks)
    if candidate_block is not None:
        blocks.append(candidate_block)
    collisions = check_collisions(bay, blocks)
    if candidate_block is None:
        return bool(collisions)
    return any(
        result.block_a is candidate_block or result.block_b is candidate_block
        for result in collisions
    )


def can_enter(bay, placed_blocks, candidate_block):
    """
    Check crane ENTRY feasibility using the official checker.

    Returns True only when check_entry reports no obstructions.
    """
    return len(check_entry(bay, list(placed_blocks), candidate_block)) == 0


def can_exit(bay, placed_blocks, target_block):
    """
    Check crane EXIT feasibility using the official checker.

    Returns True only when check_exit reports no obstructions.
    """
    return len(check_exit(bay, list(placed_blocks), target_block)) == 0


def is_placement_feasible(bay, placed_blocks, candidate_block):
    """
    Check whether a candidate placement is feasible under the official rules.

    This wrapper does not introduce a new feasibility rule. It only combines
    the official boundary, collision, and crane-entry checks for convenience.
    """
    if not bay.contains_block(candidate_block):
        return False
    if has_spatial_collision(bay, placed_blocks, candidate_block=candidate_block):
        return False
    return can_enter(bay, placed_blocks, candidate_block)
