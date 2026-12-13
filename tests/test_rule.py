"""Unit tests for WeirKV's latency model and offline concurrency-limit rule (Section IV)."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from weirkv.rule import (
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


REPO_ROOT = Path(__file__).resolve().parents[1]
ART_DIR = REPO_ROOT / "artifacts"


class TestOfflineRule(unittest.TestCase):
    def test_stream_runtime_selects_k3(self) -> None:
        prof = StepTimeProfile.from_csv(ART_DIR / "stream/theta_stream.csv", engine="stream-per-request")
        decision = select_concurrency_limit(prof, burst_size=8, candidates=[1, 2, 3, 4, 6])
        self.assertEqual(decision.recommended_limit, 3)
        self.assertEqual(decision.recommended_case, ScalingCase.CASE1_KEEPS_THROUGHPUT)

        by_k = {ev.limit: ev for ev in decision.evaluations}
        self.assertEqual(by_k[1].case, ScalingCase.CASE2_TRADEOFF)
        self.assertEqual(by_k[2].case, ScalingCase.CASE2_TRADEOFF)
        self.assertEqual(by_k[3].case, ScalingCase.CASE1_KEEPS_THROUGHPUT)
        self.assertEqual(by_k[4].case, ScalingCase.CASE1_KEEPS_THROUGHPUT)
        self.assertEqual(by_k[6].case, ScalingCase.CASE1_KEEPS_THROUGHPUT)

        # Matches paper Fig. 7(b) predicted throughput deltas
        self.assertAlmostEqual(by_k[2].delta_x_pct, -4.22, places=1)
        self.assertAlmostEqual(by_k[3].delta_x_pct, 11.12, places=1)
        self.assertAlmostEqual(by_k[4].delta_x_pct, 9.93, places=1)

    def test_vllm_all_11_table4_cells(self) -> None:
        files = sorted((ART_DIR / "vllm").glob("vllm_prop1_*.json"))
        self.assertEqual(len(files), 6)
        checked = 0
        abs_errors: list[float] = []
        for fp in files:
            raw = json.loads(fp.read_text(encoding="utf-8"))
            prof = StepTimeProfile(
                theta_ms={int(k): float(v) for k, v in raw["theta_ms"].items()},
                engine="vllm",
                model=raw["model"],
                context_tokens=raw["context_tokens"],
                tp_size=raw["tp"],
            )
            burst = int(raw["burst_size"])
            decision = select_concurrency_limit(prof, burst_size=burst)
            # Every tested vLLM configuration keeps concurrency unlimited by default
            self.assertIsNone(decision.recommended_limit)

            for key in ("limit_k4", "limit_k2"):
                if key not in raw["summary"]:
                    continue
                cell = raw["summary"][key]
                k = int(cell["k"])
                ev = evaluate_limit(prof, burst, k)
                meas_dm = float(cell["mean_delta_pct"])
                meas_dx = float(cell["tput_delta_pct"])
                self.assertEqual(ev.delta_m_pct > 0, meas_dm > 0)
                self.assertEqual(ev.delta_x_pct < 0, meas_dx < 0)
                abs_errors.append(abs(ev.delta_m_pct - meas_dm))
                checked += 1

        self.assertEqual(checked, 11)
        abs_errors.sort()
        median_err = abs_errors[len(abs_errors) // 2]
        self.assertLess(median_err, 0.7)

    def test_affine_balance_point_eq9(self) -> None:
        # Exact affine theta(b) = 12 + 3*b => b* = 4.0
        prof = StepTimeProfile({b: 12.0 + 3.0 * b for b in (1, 2, 4, 6, 8)})
        fit = fit_affine_step_time(prof)
        self.assertAlmostEqual(fit.a_shared_ms, 12.0, places=6)
        self.assertAlmostEqual(fit.d_per_req_ms, 3.0, places=6)
        self.assertAlmostEqual(fit.balance_point_b_star, 4.0, places=6)
        self.assertAlmostEqual(fit.r_squared, 1.0, places=6)

        # Under affine step time, k > b* helps latency (Case 2) and k <= b* hurts/ties (Case 3)
        self.assertEqual(evaluate_limit(prof, 8, 4).delta_m, 0.0)
        self.assertLess(evaluate_limit(prof, 8, 6).delta_m, 0.0)
        self.assertGreater(evaluate_limit(prof, 8, 2).delta_m, 0.0)

    def test_error_bound_and_unequal_lengths(self) -> None:
        # Eq. (10): at boundary Delta M = 0, eps = 0.02 -> bound = 0.02 / 0.98
        self.assertAlmostEqual(measurement_error_bound(0.0, 0.02), 0.02 / 0.98, places=6)
        # Corollary 1 / Eq. (11): lambda <= 1 -> 1.5; lambda = 3 -> 2.5
        self.assertAlmostEqual(unequal_length_threshold(0.5), 1.5, places=6)
        self.assertAlmostEqual(unequal_length_threshold(1.0), 1.5, places=6)
        self.assertAlmostEqual(unequal_length_threshold(3.0), 2.5, places=6)

    def test_continuous_integral_and_jensen_overestimate(self) -> None:
        prof = StepTimeProfile.from_csv(ART_DIR / "stream/theta_stream.csv")
        # Concurrency drops mid-run from 8 -> 2 -> mean-concurrency estimate overpredicts
        h_exact, h_mean = integrate_continuous_decode([(5.0, 8), (20.0, 2)], prof, solo_work_s=5.0)
        self.assertGreater(h_mean, h_exact)

    def test_copy_permits_omitted_slice_saves_70_pct(self) -> None:
        full_cache = 2339 * 1024 * 1024
        _, buf_full = compute_copy_permits(full_cache * 2, full_cache, retained_ratio=0.75, prefix_cached_on_gpu=False)
        m_vllm, buf_vllm = compute_copy_permits(full_cache * 2, full_cache, retained_ratio=0.75, restore_cap_ratio=0.05, prefix_cached_on_gpu=True)
        # Omitted (0.25) + restore cap (0.05) = 0.30 of full cache (70% smaller than full-prefix copy)
        self.assertAlmostEqual(buf_vllm / full_cache, 0.30, places=3)
        self.assertGreaterEqual(m_vllm, 6)
        self.assertGreater(buf_full, buf_vllm)


if __name__ == "__main__":
    unittest.main()
