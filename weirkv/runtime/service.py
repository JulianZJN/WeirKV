"""Open-arrival multi-turn agent service runner (§VI-F, Fig. 11).

Schedules open-arrival multi-turn sessions (e.g., 16 sessions per block, 4 turns each)
under a fixed GPU session-slot limit k (WeirKV uses k=3 from the offline rule; baselines
compare copy-first with 4 slots and no-lock with 8 slots). Waiting sessions remain in
host memory until a slot opens, cutting peak GPU memory alongside response time.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import statistics
import time
from typing import Any, Callable, Sequence

from weirkv.concurrency import FIFODecodeGate


@dataclass(frozen=True)
class SessionSpec:
    """One arriving multi-turn session in an open-arrival replay block."""

    session_id: str
    arrival_offset_s: float
    recover_on_arrival: bool
    turns: tuple[Any, ...]


@dataclass(frozen=True)
class TurnRecord:
    """Per-turn response-time breakdown matching Fig. 11(a)."""

    session_id: str
    turn_index: int
    slot_wait_s: float
    archive_s: float
    earlier_turns_s: float
    own_call_s: float
    total_response_s: float
    correct: bool
    met_slo: bool


@dataclass(frozen=True)
class ServiceBlockSummary:
    """Aggregate metrics for one open-arrival replay block (Fig. 11(c)-(d))."""

    design: str
    session_slots: int
    slo_s: float
    n_sessions: int
    n_turns: int
    mean_response_s: float
    goodput_per_s: float
    wall_s: float
    turns: tuple[TurnRecord, ...] = field(repr=False)


class OpenArrivalServiceRunner:
    """Replays open-arrival multi-turn sessions with strict FIFO session-slot admission."""

    def __init__(
        self,
        *,
        design: str,
        session_slots: int,
        slo_s: float = 120.0,
    ) -> None:
        if session_slots <= 0:
            raise ValueError(f"session_slots must be positive, got {session_slots}")
        self.design = design
        self.session_slots = session_slots
        self.slo_s = float(slo_s)
        self.slot_gate = FIFODecodeGate(limit=session_slots)

    def run_block(
        self,
        sessions: Sequence[SessionSpec],
        *,
        archive_fn: Callable[[SessionSpec], Any],
        turn_fn: Callable[[SessionSpec, int, Any, Any], tuple[bool, Any]],
        cleanup_fn: Callable[[Any], None] | None = None,
        time_scale: float = 1.0,
    ) -> ServiceBlockSummary:
        """Execute all sessions according to their open-arrival offsets and collect metrics."""
        t_block0 = time.perf_counter()

        def _run_session(spec: SessionSpec) -> list[TurnRecord]:
            target_t = t_block0 + spec.arrival_offset_s * time_scale
            sleep_s = target_t - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)
            t_arrived = time.perf_counter()

            records: list[TurnRecord] = []
            with self.slot_gate.admit(spec.session_id) as slot_wait_s:
                t_arch0 = time.perf_counter()
                state = archive_fn(spec)
                archive_s = time.perf_counter() - t_arch0
                earlier_s = 0.0
                try:
                    for turn_idx, turn_payload in enumerate(spec.turns):
                        t_call0 = time.perf_counter()
                        ok, state = turn_fn(spec, turn_idx, turn_payload, state)
                        own_s = time.perf_counter() - t_call0
                        total_s = time.perf_counter() - t_arrived
                        records.append(
                            TurnRecord(
                                session_id=spec.session_id,
                                turn_index=turn_idx,
                                slot_wait_s=slot_wait_s,
                                archive_s=archive_s,
                                earlier_turns_s=earlier_s,
                                own_call_s=own_s,
                                total_response_s=total_s,
                                correct=bool(ok),
                                met_slo=bool(ok and total_s <= self.slo_s),
                            )
                        )
                        earlier_s += own_s
                finally:
                    if cleanup_fn is not None:
                        cleanup_fn(state)
            return records

        all_records: list[TurnRecord] = []
        with ThreadPoolExecutor(max_workers=max(1, len(sessions))) as pool:
            futs = [pool.submit(_run_session, spec) for spec in sessions]
            for fut in as_completed(futs):
                all_records.extend(fut.result())

        wall_s = max(1e-9, time.perf_counter() - t_block0)
        mean_resp = statistics.mean(r.total_response_s for r in all_records) if all_records else 0.0
        n_good = sum(1 for r in all_records if r.met_slo)
        return ServiceBlockSummary(
            design=self.design,
            session_slots=self.session_slots,
            slo_s=self.slo_s,
            n_sessions=len(sessions),
            n_turns=len(all_records),
            mean_response_s=mean_resp,
            goodput_per_s=n_good / wall_s,
            wall_s=wall_s,
            turns=tuple(all_records),
        )
