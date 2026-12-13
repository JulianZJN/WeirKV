"""WeirKV: Modeling and Controlling KV-Cache Recovery Contention in Shared LLM Serving."""

from __future__ import annotations

from weirkv.concurrency import (
    CopyPermitPool,
    FIFODecodeGate,
    ReadWriteRecoveryLock,
    WeirKVController,
)
from weirkv.rule import (
    AffineFit,
    LimitDecision,
    LimitEvaluation,
    ScalingCase,
    StepTimeProfile,
    compute_copy_permits,
    evaluate_limit,
    fit_affine_step_time,
    integrate_continuous_decode,
    measurement_error_bound,
    select_concurrency_limit,
    unequal_length_threshold,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AffineFit",
    "CopyPermitPool",
    "FIFODecodeGate",
    "LimitDecision",
    "LimitEvaluation",
    "ReadWriteRecoveryLock",
    "ScalingCase",
    "StepTimeProfile",
    "WeirKVController",
    "compute_copy_permits",
    "evaluate_limit",
    "fit_affine_step_time",
    "integrate_continuous_decode",
    "measurement_error_bound",
    "select_concurrency_limit",
    "unequal_length_threshold",
]
