"""Offline latency model and closed-form concurrency-limit rule (Section IV).

Implements:
  - Proposition 1 (Eqs. 6-8) and Table I scaling-case classification, including
    exact group-sum handling when a candidate limit k does not divide burst size B.
  - Affine step-time model theta(b) = a + d*b and balance point b* = a/d (Eq. 9).
  - Profiling noise sensitivity bound (Eq. 10).
  - Corollary 1 for unequal output lengths under FIFO admission (Eq. 11).
  - Continuous-time concurrency integral (Eq. 5) and Jensen mean-concurrency comparison.
  - Copy-permit sizing from GPU copy-memory budget (Eq. 3, Section V-B).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


class ScalingCase(str, Enum):
    """Three step-time scaling cases from Table I (Proposition 1)."""

    CASE1_KEEPS_THROUGHPUT = "Case 1 (keeps throughput)"
    CASE2_TRADEOFF = "Case 2 (latency/throughput trade-off)"
    CASE3_HARMFUL = "Case 3 (harmful: keep unlimited)"


@dataclass(frozen=True)
class StepTimeProfile:
    """Offline measured per-step decode duration theta(b) in milliseconds."""

    theta_ms: Mapping[int, float]
    engine: str = "unknown"
    model: str = "unknown"
    context_tokens: int | None = None
    tp_size: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized: dict[int, float] = {}
        for k, v in self.theta_ms.items():
            b = int(k)
            val = float(v)
            if b <= 0:
                raise ValueError(f"Concurrency b must be positive, got {b}")
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"Step time theta({b}) must be positive and finite, got {val}")
            normalized[b] = val
        if not normalized:
            raise ValueError("StepTimeProfile requires at least one concurrency measurement.")
        object.__setattr__(self, "theta_ms", normalized)

    @property
    def concurrencies(self) -> tuple[int, ...]:
        return tuple(sorted(self.theta_ms.keys()))

    def theta(self, b: int) -> float:
        if b not in self.theta_ms:
            raise KeyError(
                f"Step time theta({b}) not in profile (available: {self.concurrencies})"
            )
        return self.theta_ms[b]

    def ratio(self, burst_size: int, limit: int) -> float:
        return self.theta(burst_size) / self.theta(limit)

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        engine: str = "unknown",
        model: str = "unknown",
        context_tokens: int | None = None,
        tp_size: int | None = None,
    ) -> StepTimeProfile:
        """Load theta(b) from a CSV/TSV with columns (b, theta_ms | mean_ms | tpot_ms)."""
        file_path = Path(path)
        delimiter = "\t" if file_path.suffix.lower() == ".tsv" else ","
        with file_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            if reader.fieldnames is None:
                raise ValueError(f"Empty profile table: {file_path}")
            fields = {name.strip(): name for name in reader.fieldnames}
            b_col = next((fields[c] for c in ("b", "concurrency", "batch_size") if c in fields), None)
            t_col = next(
                (fields[c] for c in ("theta_ms", "mean_ms", "tpot_ms", "step_ms") if c in fields),
                None,
            )
            if b_col is None or t_col is None:
                raise ValueError(
                    f"Expected columns (b, theta_ms/mean_ms) in {file_path}, found {reader.fieldnames}"
                )
            theta: dict[int, float] = {}
            for row in reader:
                if not row.get(b_col):
                    continue
                b_val = int(float(row[b_col]))
                t_val = float(row[t_col])
                theta[b_val] = t_val
                if context_tokens is None and "context_tokens" in fields and row[fields["context_tokens"]]:
                    context_tokens = int(float(row[fields["context_tokens"]]))
        return cls(
            theta_ms=theta,
            engine=engine,
            model=model,
            context_tokens=context_tokens,
            tp_size=tp_size,
            metadata={"source": str(file_path)},
        )

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        context_tokens: int | None = None,
    ) -> StepTimeProfile:
        """Load theta(b) from a JSON profile (either flat {theta_ms: ...} or profiler cells)."""
        file_path = Path(path)
        payload = json.loads(file_path.read_text(encoding="utf-8"))

        if "theta_ms" in payload and isinstance(payload["theta_ms"], Mapping):
            theta = {int(k): float(v) for k, v in payload["theta_ms"].items()}
            return cls(
                theta_ms=theta,
                engine=str(payload.get("engine", "unknown")),
                model=str(payload.get("model", "unknown")),
                context_tokens=payload.get("context_tokens", context_tokens),
                tp_size=payload.get("tp") or payload.get("tp_size"),
                metadata={"source": str(file_path)},
            )

        if "cells" in payload and isinstance(payload["cells"], Mapping):
            cells = payload["cells"]
            key = str(context_tokens) if context_tokens is not None else sorted(cells.keys(), key=int)[0]
            if key not in cells:
                raise KeyError(
                    f"Context length {key} not in {file_path} (available: {sorted(cells.keys(), key=int)})"
                )
            cell = cells[key]
            theta = {
                int(b): float(entry["theta_ms"] if isinstance(entry, Mapping) else entry)
                for b, entry in cell.items()
            }
            return cls(
                theta_ms=theta,
                engine=str(payload.get("engine", "vllm")),
                model=str(payload.get("model", "unknown")),
                context_tokens=int(key),
                tp_size=payload.get("tp"),
                metadata={"source": str(file_path), "tag": payload.get("tag")},
            )

        raise ValueError(f"Unrecognized JSON profile format in {file_path}")

    @classmethod
    def load(cls, path: str | Path, **kwargs: Any) -> StepTimeProfile:
        p = Path(path)
        if p.suffix.lower() == ".json":
            return cls.from_json(p, context_tokens=kwargs.get("context_tokens"))
        return cls.from_csv(p, **kwargs)


@dataclass(frozen=True)
class LimitEvaluation:
    """Result of evaluating one candidate concurrency limit k against burst size B."""

    burst_size: int
    limit: int
    theta_burst_ms: float
    theta_limit_ms: float
    step_ratio: float
    latency_threshold: float
    throughput_threshold: float
    rho_n: float
    delta_m: float
    delta_x: float
    case: ScalingCase
    exact_divisible: bool

    @property
    def delta_m_pct(self) -> float:
        return self.delta_m * 100.0

    @property
    def delta_x_pct(self) -> float:
        return self.delta_x * 100.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "burst_size": self.burst_size,
            "limit": self.limit,
            "theta_burst_ms": round(self.theta_burst_ms, 4),
            "theta_limit_ms": round(self.theta_limit_ms, 4),
            "step_ratio": round(self.step_ratio, 4),
            "latency_threshold": round(self.latency_threshold, 4),
            "throughput_threshold": round(self.throughput_threshold, 4),
            "rho_n": round(self.rho_n, 4),
            "delta_m_pct": round(self.delta_m_pct, 2),
            "delta_x_pct": round(self.delta_x_pct, 2),
            "case": self.case.value,
            "exact_divisible": self.exact_divisible,
        }


@dataclass(frozen=True)
class LimitDecision:
    """Offline concurrency-limit selection result for a deployment tier (Section V-C)."""

    burst_size: int
    recommended_limit: int | None
    recommended_case: ScalingCase
    evaluations: tuple[LimitEvaluation, ...]
    affine_fit: AffineFit | None
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "burst_size": self.burst_size,
            "recommended_limit": self.recommended_limit,
            "recommended_limit_label": "unlimited" if self.recommended_limit is None else str(self.recommended_limit),
            "recommended_case": self.recommended_case.value,
            "rationale": self.rationale,
            "affine_fit": self.affine_fit.to_dict() if self.affine_fit else None,
            "candidates": [ev.to_dict() for ev in self.evaluations],
        }


@dataclass(frozen=True)
class AffineFit:
    """Least-squares affine step-time fit theta(b) = a + d*b (Eq. 9)."""

    a_shared_ms: float
    d_per_req_ms: float
    balance_point_b_star: float
    r_squared: float

    def predict_ms(self, b: float) -> float:
        return self.a_shared_ms + self.d_per_req_ms * b

    def to_dict(self) -> dict[str, float]:
        return {
            "a_shared_ms": round(self.a_shared_ms, 4),
            "d_per_req_ms": round(self.d_per_req_ms, 4),
            "balance_point_b_star": round(self.balance_point_b_star, 4),
            "r_squared": round(self.r_squared, 5),
        }


def evaluate_limit(
    profile: StepTimeProfile,
    burst_size: int,
    limit: int,
    *,
    exact_single_burst_remainder: bool = False,
) -> LimitEvaluation:
    """Evaluate candidate concurrency limit k against burst size B (Proposition 1 & Table I).

    Uses the closed-form expressions from Proposition 1 (Eqs. 6-8) and Table I:
        rho_n = (theta(B) / theta(k)) / ((B + k) / (2 * k))
        Delta M = 1 / rho_n - 1
        Delta X = (k * theta(B)) / (B * theta(k)) - 1

    Set ``exact_single_burst_remainder=True`` to compute finite single-burst group sums
    with a smaller final group of size ``r = B mod k`` running at ``theta(r)`` (Section IV-B).
    """
    if limit <= 0 or limit >= burst_size:
        raise ValueError(f"Candidate limit k must satisfy 1 <= k < B (got k={limit}, B={burst_size}).")

    theta_b = profile.theta(burst_size)
    theta_k = profile.theta(limit)
    step_ratio = theta_b / theta_k

    divisible = (burst_size % limit) == 0
    lat_thresh = (burst_size + limit) / (2.0 * limit)
    tput_thresh = burst_size / float(limit)

    if (not exact_single_burst_remainder) or divisible or (burst_size % limit) not in profile.theta_ms:
        rho_n = step_ratio / lat_thresh
        delta_m = (1.0 / rho_n) - 1.0
        delta_x = (limit * theta_b) / (burst_size * theta_k) - 1.0
    else:
        q, rem = divmod(burst_size, limit)
        theta_rem = profile.theta(rem)
        mean_k = (
            limit * (q * (q + 1) / 2.0) * theta_k
            + rem * (q * theta_k + theta_rem)
        ) / float(burst_size)
        makespan_k = q * theta_k + theta_rem
        delta_m = (mean_k / theta_b) - 1.0
        delta_x = (theta_b / makespan_k) - 1.0
        rho_n = theta_b / mean_k

    # Table I classification.
    if delta_x >= -1e-12:
        case = ScalingCase.CASE1_KEEPS_THROUGHPUT
    elif delta_m < -1e-12:
        case = ScalingCase.CASE2_TRADEOFF
    else:
        case = ScalingCase.CASE3_HARMFUL

    return LimitEvaluation(
        burst_size=burst_size,
        limit=limit,
        theta_burst_ms=theta_b,
        theta_limit_ms=theta_k,
        step_ratio=step_ratio,
        latency_threshold=lat_thresh,
        throughput_threshold=tput_thresh,
        rho_n=rho_n,
        delta_m=delta_m,
        delta_x=delta_x,
        case=case,
        exact_divisible=divisible,
    )


def select_concurrency_limit(
    profile: StepTimeProfile,
    burst_size: int,
    candidates: Sequence[int] | None = None,
    *,
    allow_case2: bool = False,
) -> LimitDecision:
    """Run WeirKV's 3-step offline concurrency-limit rule (Section V-C, Table I).

    1. Evaluate each candidate limit k < B using measured step times theta(b).
    2. If any candidate falls in Case 1 (preserves/raises throughput and lowers latency),
       pick the smallest Case 1 limit.
    3. Otherwise leave concurrency unlimited (k = None) by default, or pick the lowest-
       latency Case 2 candidate when allow_case2=True.
    """
    if candidates is None:
        cand_list = sorted(b for b in profile.concurrencies if 1 <= b < burst_size)
    else:
        cand_list = sorted(set(int(k) for k in candidates if 1 <= int(k) < burst_size))

    if not cand_list:
        raise ValueError(f"No valid candidate limits 1 <= k < {burst_size} in profile {profile.concurrencies}.")

    evaluations = tuple(evaluate_limit(profile, burst_size, k) for k in cand_list)
    affine = fit_affine_step_time(profile) if len(profile.concurrencies) >= 2 else None

    case1 = [ev for ev in evaluations if ev.case is ScalingCase.CASE1_KEEPS_THROUGHPUT]
    case2 = [ev for ev in evaluations if ev.case is ScalingCase.CASE2_TRADEOFF]

    if case1:
        chosen = min(case1, key=lambda ev: ev.limit)
        rationale = (
            f"Selected smallest Case 1 limit k={chosen.limit}: theta({burst_size})/theta({chosen.limit})="
            f"{chosen.step_ratio:.2f} >= {chosen.throughput_threshold:.2f}, predicting "
            f"Delta M={chosen.delta_m_pct:+.1f}% and Delta X={chosen.delta_x_pct:+.1f}%."
        )
        return LimitDecision(
            burst_size=burst_size,
            recommended_limit=chosen.limit,
            recommended_case=ScalingCase.CASE1_KEEPS_THROUGHPUT,
            evaluations=evaluations,
            affine_fit=affine,
            rationale=rationale,
        )

    if allow_case2 and case2:
        chosen = min(case2, key=lambda ev: ev.delta_m)
        rationale = (
            f"No Case 1 limit exists; allow_case2 enabled -> selected lowest-latency Case 2 limit "
            f"k={chosen.limit} (Delta M={chosen.delta_m_pct:+.1f}%, Delta X={chosen.delta_x_pct:+.1f}%)."
        )
        return LimitDecision(
            burst_size=burst_size,
            recommended_limit=chosen.limit,
            recommended_case=ScalingCase.CASE2_TRADEOFF,
            evaluations=evaluations,
            affine_fit=affine,
            rationale=rationale,
        )

    if case2:
        rationale = (
            f"No Case 1 limit exists; every candidate reduces throughput. Keeping concurrency "
            f"unlimited (k=inf) by default (Case 2 latency/throughput trade-off available at "
            f"k={[ev.limit for ev in case2]})."
        )
        rec_case = ScalingCase.CASE2_TRADEOFF
    else:
        rationale = (
            f"All tested limits fall in Case 3 (rho_n <= 1): limiting concurrency would lower "
            f"throughput without lowering mean latency. Keeping concurrency unlimited (k=inf)."
        )
        rec_case = ScalingCase.CASE3_HARMFUL

    return LimitDecision(
        burst_size=burst_size,
        recommended_limit=None,
        recommended_case=rec_case,
        evaluations=evaluations,
        affine_fit=affine,
        rationale=rationale,
    )


def fit_affine_step_time(profile: StepTimeProfile) -> AffineFit:
    """Fit theta(b) = a + d*b via ordinary least squares and compute b* = a/d (Eq. 9)."""
    xs = [float(b) for b in profile.concurrencies]
    ys = [profile.theta(b) for b in profile.concurrencies]
    n = len(xs)
    if n < 2:
        raise ValueError("Affine fit requires at least two concurrency points.")

    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    if sxx <= 0.0:
        raise ValueError("Concurrency points must contain at least two distinct values.")

    d = sxy / sxx
    a = mean_y - d * mean_x
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    ss_res = sum((y - (a + d * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 1.0
    b_star = (a / d) if d > 0.0 else float("inf")
    return AffineFit(
        a_shared_ms=a,
        d_per_req_ms=d,
        balance_point_b_star=b_star,
        r_squared=r2,
    )


def measurement_error_bound(delta_m: float, relative_error: float) -> float:
    """Worst-case latency-prediction deviation under step-ratio noise eps (Eq. 10).

    |hat(Delta M) - Delta M| <= (1 + Delta M) * eps / (1 - eps), for eps in [0, 1).
    """
    if not (0.0 <= relative_error < 1.0):
        raise ValueError(f"relative_error must lie in [0, 1), got {relative_error}")
    return (1.0 + delta_m) * relative_error / (1.0 - relative_error)


def unequal_length_threshold(length_ratio: float) -> float:
    """Step-time ratio threshold theta(2k)/theta(k) for unequal output lengths (Corollary 1, Eq. 11).

    For B = 2k FIFO requests where the leading k requests have length nu_1 and the queued k
    requests have length nu_2 (lambda = nu_1 / nu_2):
        theta(2k) / theta(k) > 1 + max(1, lambda) / 2.
    """
    if length_ratio <= 0.0:
        raise ValueError(f"length_ratio must be positive, got {length_ratio}")
    return 1.0 + max(1.0, float(length_ratio)) / 2.0


def integrate_continuous_decode(
    segments: Sequence[tuple[float, int]],
    profile: StepTimeProfile,
    solo_work_s: float,
) -> tuple[float, float]:
    """Solve Eq. (5) for decoding duration h_i and compare with mean-concurrency estimate.

    Args:
        segments: Sequence of (duration_s, active_concurrency_b) intervals along a trace.
        profile: Measured step-time profile containing b=1 and every b in segments.
        solo_work_s: Solo decoding demand w_i (seconds at concurrency b=1).

    Returns:
        (h_continuous_s, h_mean_concurrency_s) where the second value evaluates step cost
        at the time-averaged concurrency over [0, h_continuous_s], illustrating Jensen's
        inequality whenever concurrency varies mid-run.
    """
    if solo_work_s <= 0.0:
        raise ValueError("solo_work_s must be positive.")
    theta1 = profile.theta(1)
    remaining = float(solo_work_s)
    elapsed = 0.0
    b_time_sum = 0.0

    for dur_s, b in segments:
        if dur_s <= 0.0:
            continue
        rate = theta1 / profile.theta(int(b))
        progress = rate * dur_s
        if progress >= remaining - 1e-12:
            dt = remaining / rate
            elapsed += dt
            b_time_sum += b * dt
            remaining = 0.0
            break
        elapsed += dur_s
        b_time_sum += b * dur_s
        remaining -= progress

    if remaining > 1e-9:
        last_b = int(segments[-1][1]) if segments else 1
        dt = remaining / (theta1 / profile.theta(last_b))
        elapsed += dt
        b_time_sum += last_b * dt

    b_bar = b_time_sum / elapsed
    # Interpolate theta(b_bar) linearly between adjacent measured integers for the Jensen baseline.
    bs = profile.concurrencies
    if b_bar <= bs[0]:
        theta_bar = profile.theta(bs[0])
    elif b_bar >= bs[-1]:
        theta_bar = profile.theta(bs[-1])
    else:
        lo = max(b for b in bs if b <= b_bar)
        hi = min(b for b in bs if b >= b_bar)
        if lo == hi:
            theta_bar = profile.theta(lo)
        else:
            alpha = (b_bar - lo) / (hi - lo)
            theta_bar = (1.0 - alpha) * profile.theta(lo) + alpha * profile.theta(hi)

    h_mean_est = solo_work_s * (theta_bar / theta1)
    return elapsed, h_mean_est


def compute_copy_permits(
    budget_bytes: int,
    full_cache_bytes: int,
    *,
    retained_ratio: float = 0.75,
    restore_cap_ratio: float = 0.05,
    prefix_cached_on_gpu: bool = False,
) -> tuple[int, int]:
    """Compute copy-permit count m = floor(M_copy / M_buf) and per-permit buffer bytes (Section V-B).

    When the serving engine already holds the retained entries A on GPU (e.g., vLLM
    automatic prefix cache), WeirKV copies only the omitted slice (1 - r)L plus restored
    entries K (at most s*L), shrinking M_buf from full_cache_bytes to (1 - r + s)*full_cache_bytes
    (e.g., 0.30x at r=0.75, s=0.05 -> 70% less copy memory).
    """
    if budget_bytes <= 0 or full_cache_bytes <= 0:
        raise ValueError("budget_bytes and full_cache_bytes must be positive.")
    if not (0.0 < retained_ratio < 1.0):
        raise ValueError(f"retained_ratio must be in (0, 1), got {retained_ratio}")
    if prefix_cached_on_gpu:
        buf_bytes = int(math.ceil(full_cache_bytes * ((1.0 - retained_ratio) + restore_cap_ratio)))
    else:
        buf_bytes = int(math.ceil(full_cache_bytes * retained_ratio))
    permits = max(1, budget_bytes // max(1, buf_bytes))
    return permits, buf_bytes
