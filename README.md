<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="docs/assets/sessions-mobile-dark.svg">
  <source media="(max-width: 640px)" srcset="docs/assets/sessions-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/sessions-dark.svg">
  <img src="docs/assets/sessions-light.svg" width="100%" alt="WeirKV — Concurrency control for KV-cache recovery. Each row shows one Qwen3-8B session. Gray shows waiting and setup, and four colors mark the four turns. The 96 rows combine six runs with three active slots.">
</picture>

<p align="center">
  Junning&nbsp;Zhu<sup>1</sup> &nbsp; Jianxiong&nbsp;Guo<sup>1,2</sup> &nbsp; Jiandian&nbsp;Zeng<sup>2</sup> &nbsp; Zhiqing&nbsp;Tang<sup>2</sup> &nbsp; Tian&nbsp;Wang<sup>2</sup> &nbsp; Weijia&nbsp;Jia<sup>1,2</sup>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/universities-dark.svg">
    <img src="docs/assets/universities.svg" width="458" alt="1. Beijing Normal-Hong Kong Baptist University · 2. Beijing Normal University">
  </picture>
</p>

**How many requests should decode together?** WeirKV turns a one-time offline step-time profile into a closed-form concurrency limit *k*, with **zero online tuning** and **100% identical restored KV entries and outputs**. One rule works across serving architectures: on the Qwen3-8B stream runtime, capping active decoding at **three of eight** requests cuts mean latency by **19.6%** and raises throughput by **13.0%** compared with the same system without a concurrency limit.

[Results](#results) · [Quickstart](#quickstart) · [How it works](#how-it-works) · [Cite](#citation)

## Results

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="docs/assets/performance-mobile-dark.svg">
  <source media="(max-width: 640px)" srcset="docs/assets/performance-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/performance-dark.svg">
  <img src="docs/assets/performance-light.svg" width="100%" alt="Qwen3-8B stream runtime with k = 3 versus no limit, 19.6% lower latency and 13.0% higher throughput. Under high load, three versus eight concurrent sessions gives 14.6% faster mean response and 22.2% higher goodput.">
</picture>

<sub>[Stream runtime](artifacts/stream/table3_stream_control.json) and [four-turn agent service](artifacts/service/service_six_blocks.json) on Qwen3-8B with 16.6K tokens of context. Goodput measures correct responses per second, counting those delivered within 120 seconds.</sub>

**Multi-turn agents.** Under high load, WeirKV simultaneously cuts mean response time by **14.6%**, raises goodput by **22.2%**, and lowers peak GPU memory by **31%** (`11.35` vs. `16.54 GiB/GPU`) compared with eight concurrent sessions, winning on both latency and goodput in **all 6 of 6** paired runs. It also beats four-slot `copy-first` by **9–11%** in response time and **14%** in high-load goodput with lower peak memory.

**[vLLM](artifacts/vllm/).** On unmodified vLLM (CUDA graphs, FlashAttention, and automatic prefix caching intact), the offline rule predicts both latency and throughput directions in **11 of 11** configurations with a **0.58 percentage-point** median error, automatically avoiding **7–71%** latency penalties from static concurrency caps. Reusing the GPU prefix cache cuts [copy memory](artifacts/vllm/table5_vllm_recovery.json) by **70%** and halves recovery latency compared with full-prefix copying, eliminates **15–19×** bystander P99 tail-latency spikes from chunked recomputation (keeping P99 ITL within **1.5 ms**), and stays within **1.6–3.7%** of an ideal server that skips recovery.

## Quickstart

From the repository root, run the bundled profiles on CPU with Python 3.10+.

```bash
python -m pip install -e .
weirkv verify-paper
```

Look for **`k = 3`** on the [stream profile](artifacts/stream/theta_stream.csv) and **`11/11`** matching predictions on [vLLM](artifacts/vllm/).

<details>
<summary><strong>Choose a limit from a profile</strong></summary>

```bash
weirkv decide --profile artifacts/stream/theta_stream.csv --burst 8
```

Use the same profile in Python to configure a controller.

```python
from weirkv import StepTimeProfile, WeirKVController, select_concurrency_limit

profile = StepTimeProfile.load("artifacts/stream/theta_stream.csv")
decision = select_concurrency_limit(profile, burst_size=8)

controller = WeirKVController(
    copy_permits=2,
    concurrency_limit=decision.recommended_limit,
)
```

See [the controller](weirkv/concurrency.py) for request admission and [the runtime](weirkv/runtime/) for a complete example.

</details>

<details>
<summary><strong>Profile your own GPU</strong></summary>

Install the [stream runtime dependencies](requirements/stream.txt) or the [vLLM dependencies](requirements/vllm.txt) for your engine. Run the matching profiler with `--enable-gpu` to collect step times.

```bash
weirkv profile stream --model Qwen/Qwen3-8B --context-len 16634 \
  --output runs/stream_theta --enable-gpu

weirkv decide --profile runs/stream_theta/theta_stream.csv --burst 8
```

```bash
weirkv profile vllm --model Qwen/Qwen3-8B --tp 2 \
  --lengths 16634,32768 --output runs/vllm_theta --enable-gpu
```

[Profiling and experiment guide](REPRODUCIBILITY.md)

</details>

## How it works

Partial KV caching fits more long-context sessions onto a GPU by keeping part of each cache resident and restoring omitted entries from host memory on demand. WeirKV eliminates exclusive selection locks with permanent request-local hooks, so co-running requests keep decoding uninterrupted while missing entries are scored and fetched.

Because each extra concurrent decode slows every active step, the [offline rule](weirkv/rule.py) adapts automatically to each engine's measured step-time curve θ(*b*). On the [Qwen3-8B stream profile](artifacts/stream/theta_stream.csv), a step drops from **327.7 ms** at eight active requests to **110.6 ms** at three (**3× faster per step**), so the rule picks `k = 3` to win on both latency and throughput. On near-affine continuous-batching engines like vLLM, the same rule keeps concurrency open so static caps never hurt throughput. A separate [copy permit pool](weirkv/concurrency.py) bounds recovery GPU memory independently of decode admission.

### The same 16 sessions, replayed twice

Follow the **seventh row** in the first high-load run. With three active slots, the session queues briefly at arrival, then decodes nearly **3× faster per step** and finishes its fourth turn **104 seconds earlier** than with eight concurrent sessions. Pale gray shows queue wait, blue-gray shows setup, and the four colors mark successive turns.

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="docs/assets/replay-mobile-dark.svg">
  <source media="(max-width: 640px)" srcset="docs/assets/replay-mobile-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/replay-dark.svg">
  <img src="docs/assets/replay-light.svg" width="100%" alt="First paired run, 16 sessions in arrival order. With eight active sessions mean response is 130.3 seconds. With three it is 106.0 seconds.">
</picture>

<sub>[Session timings](docs/assets/session-times.csv) in seconds from the first arrival of each run. The opening graphic combines all six three-slot runs, grouped by arrival order. Each group contains one session from each run.</sub>

<details>
<summary><strong>Reproduce the experiments</strong></summary>

The [reproduction guide](REPRODUCIBILITY.md) covers the GPU setup, workloads, and commands. To regenerate the figures and run the tests on CPU, use the bundled measurements.

```bash
python -m pip install -e ".[figures]"
weirkv figures --out figures/out
python -m unittest discover -s tests -v
```

| Experiment | Measurements | Run |
| --- | --- | --- |
| Concurrency selection | [Step times](artifacts/stream/theta_stream.csv) | [Profile](experiments/exp1_profile_and_rule.sh) |
| Stream runtime | [Latency and throughput](artifacts/stream/table3_stream_control.json) | [Stream](experiments/exp2_stream_control.sh) |
| vLLM | [KV recovery](artifacts/vllm/table5_vllm_recovery.json) | [vLLM](experiments/exp3_vllm_eval.sh) |
| Multi-turn agents | [Six paired runs](artifacts/service/service_six_blocks.json) | [Service](experiments/exp4_multiturn_service.sh) |

</details>

## Citation

**WeirKV: Modeling and Controlling KV-Cache Recovery Contention in Shared LLM Serving**<br>
Junning Zhu, Jianxiong Guo (corresponding author), Jiandian Zeng, Zhiqing Tang, Tian Wang, and Weijia Jia

<details>
<summary>BibTeX</summary>

```bibtex
@misc{weirkv2026,
  title  = {{WeirKV}: Modeling and Controlling {KV}-Cache Recovery Contention in Shared {LLM} Serving},
  author = {Zhu, Junning and Guo, Jianxiong and Zeng, Jiandian and Tang, Zhiqing and Wang, Tian and Jia, Weijia},
  year   = {2026}
}
```

</details>

---

WeirKV is released under the [Apache 2.0 License](LICENSE). Model weights and OpenHands trajectories retain their upstream licenses. The university marks belong to their respective institutions.
