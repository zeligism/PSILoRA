# Qwen2.5-1.5B 12-run hardware screen

This is an **untuned**, single-seed resource screen, not a convergence or
time-to-quality study. Compare validation losses only within an adapter-rank /
sequence-length cell. Different lengths change context, chunking and token budget.

## Matrix and launch

| Adapter rank | Sequence length | Config |
|---:|---:|---|
| 8 | 1024 | [r8_seq1024_mr4_4gpu_seed0.json](../configs/qwen_resource_screen/r8_seq1024_mr4_4gpu_seed0.json) |
| 8 | 256 | [r8_seq256_mr4_4gpu_seed0.json](../configs/qwen_resource_screen/r8_seq256_mr4_4gpu_seed0.json) |
| 64 | 1024 | [r64_seq1024_mr4_4gpu_seed0.json](../configs/qwen_resource_screen/r64_seq1024_mr4_4gpu_seed0.json) |
| 64 | 256 | [r64_seq256_mr4_4gpu_seed0.json](../configs/qwen_resource_screen/r64_seq256_mr4_4gpu_seed0.json) |

Each config runs `lora_adamw`, `f_psilora_rf0`, `f_psilora_rfr` in that order.
Low-rank metric rank is **4**: the existing multiplier interface receives 0.5
for adapter rank 8 and 0.0625 for adapter rank 64. Diagonal metrics retain their
existing meaning (rank label 0); LoRA has no metric rank. The root's `mr4` tag
identifies the workload screen, while each manifest records the actual method's
metric rank separately.

Shared settings: Qwen/Qwen2.5-1.5B; WikiText-103 raw v1; q_proj/v_proj;
four GPUs/processes on one node; sequence batch 1/device, global 4,
accumulation 1; BF16 base model; unchanged PEFT adapter-dtype behavior;
checkpointing on; alpha equals adapter rank; **seed 0**; 50 profiler warmup
and 200 measured updates; low-rank refresh every 5 updates. Total training is
250 updates, followed by the launcher's unchanged final validation.

Run from the repository root:

```bash
conda activate oplora
python scripts/benchmark_qwen_resource_screen.py --dry-run
mkdir -p logs
sbatch slurm/qwen-resource-screen-4gpu.sh
```

The dry-run prints all 12 exact torchrun commands without creating run artifacts.
The Slurm script follows the existing cscc-gpu-p partition / exclusion / time /
CPU / memory conventions. Override cluster requests with sbatch flags as needed.
It reserves four GPUs once and runs the 12 methods **sequentially**, each in a
fresh torchrun process group with exactly four workers. No nested srun/torchrun
or extra Slurm array allocation is used. Only the assigned GPUs are visible.
Slurm opens log files before the script starts: create `logs` before submission.

To select one workload (still all three methods):

```bash
sbatch slurm/qwen-resource-screen-4gpu.sh --configs configs/qwen_resource_screen/r64_seq256_mr4_4gpu_seed0.json
```

Output roots follow `output/qwen_resource_comparison_r{rank}_seq{length}_mr4_4gpu_seed0`.
Each method contains a run manifest, status record, stdout/stderr logs, four rank
profiles and trainer results. The manifest records the exact command, config
fingerprint, method, actual metric rank, Git revision, package versions and Slurm
job identifier. Profiles record observed adapter dtypes, CUDA device name,
effective training settings and optimizer settings at training start.

Failed/OOM runs do not prevent the remaining methods from being attempted, but
the launcher returns nonzero if any run is unsuccessful/incomplete. Validated
completed runs are skipped on rerun. Changed, failed or incomplete attempts are
archived beside the method directory with a `.previous.<timestamp>` suffix
before retry; stale profiles cannot contaminate a new run. `--rerun-completed`
forces fresh attempts. Do not launch overlapping jobs against the same roots.
Abrupt cancellation can leave status `running`; consult Slurm before treating
this as an active process. This launcher does not infer scheduler cancellation.

## Preserved recipes (not tuned)

| Setting | LoRA + AdamW | F-PSILoRA diagonal | F-PSILoRA low-rank |
|---|---|---|---|
| LR | 5e-4 | 0.2 | 0.2 |
| Optimizer | AdamW | scaled PSI-LoRA | scaled PSI-LoRA |
| Betas | 0.9, 0.99 | 0, 0.99 | 0, 0.95 |
| Adam epsilon | 1e-8 | non-LoRA fallback default | non-LoRA fallback default |
| Damping | N/A | 1e-5 | 1e-5 |
| Metric | N/A | diagonal | low-rank, fixed 4 |
| Clipping threshold | HF default 1 | custom optimizer 1 | custom optimizer 1 |
| Clipping mode | HF standard | bf16_output | bf16_output |

F-PSILoRA retains lookahead 0, KFAC true, metric power 0.5, update/momentum/metric
proximal values 1e-5, each minimum 1e-6, LR-scaled proximal values, additive
low-rank power mode, diagonal scale 1, metric communication auto, ordinary LoRA
autograd and no projection compilation. Its momentum multiplier 1e-10 resolves
to the optimizer's minimum rank **1**, not an absent momentum allocation.
The CLI's SGD momentum 0.9 is preserved, but scaled PSI-LoRA uses beta1=0.
Non-LoRA LR remains 1e-4. Dropout remains 0.1, weight decay 0, linear scheduler
and scheduler warmup ratio 0.03. Scheduler warmup and profiler warmup differ.

After PSI-LoRA captures clipping threshold 1, the HF argument max_grad_norm is
changed to 0 to disable duplicate HF clipping. The profile's optimizer defaults
record the actual custom threshold; the training argument alone would mislead.
No adapter cast is added; observed dtypes are reported rather than inferred
from BF16 base-model execution.

## Measurements: definitions and limitations

### Time and tokens

Headline seconds/step is the maximum **rank mean** of 200 measured,
CUDA-synchronized step samples. It is not the mean of per-step rank maxima and
does not use the unsynchronized forward/backward/optimizer phase timers.
Warmup and final validation are excluded. Step samples include end-step
instrumentation overhead; between-step host work/logging can be excluded, so
this is not an uninterrupted end-to-end interval or time-to-quality metric.

Global input-token-position throughput is `4 * block_size / seconds_per_step`.
The CLM grouping code forms full unpadded fixed-length blocks. This is nominal
packed input throughput, not a runtime non-padding token counter or the shifted
next-token loss-position count. Measured input budgets are 819,200 for length
1024 and 204,800 for length 256; total 250-step budgets are 1,024,000 and
256,000 respectively.

### CUDA memory

Measured allocated/reserved peaks are the maximum **per-device** PyTorch CUDA
allocator peak after resetting at the first measured step. Supplementary
`max_cuda_peak_*_including_warmup_bytes` take the maximum over all training step
samples, retaining observed pre-reset allocator history and warmup peaks.

**These are training-including-warmup peaks, not guaranteed process-startup or
model-loading peaks.** Initialization/validation are not independently
instrumented phases, and final validation is excluded. These counters omit CUDA
context/NCCL/non-PyTorch allocations and are not total device memory/NVML.
Do not claim startup-inclusive peak savings from them.

### Optimizer bytes

The old direct-value tensor counter missed cached `DiagLowRankMetricPower`
descriptor tensors. The corrected counter recursively visits optimizer.state
values, nested containers, dataclasses and descriptor attributes; tensor views
and aliases are deduplicated by backing storage. Parameters/gradient storage
are excluded. CPU and CUDA storage both contribute. Registered-state bytes
therefore include descriptor factors, powered diagonals, eigenbases and cached
Woodbury matrices/cholesky factors, not just direct state entries.

Exclusive scratch storage counts `_scratch_buffers` storage not already in
registered state. The accounted union is sampled directly per step; **do not
sum independently maximized state and scratch columns**. All columns are
maximized over post-step samples from the measured interval and across ranks.

This is **scoped storage accounting, not a full optimizer footprint**. It omits
out-of-state hook inputs/grad outputs, transient workspace, unregistered
attributes/caches, Python-object overhead and allocator slack. Allocator peaks
provide a complementary but different measurement. Profile schema 3 contains
the explicit definition. The compatibility field optimizer_state_tensor_bytes
now aliases corrected registered-state storage; old schema-2 values are never
substituted for corrected storage in the new report.

### Validation and outcomes

Final loss comes from trainer/all_results.json after the unchanged final
WikiText validation pass. Full validation uses the launcher's concatenation and
fixed-length chunking, including its per-map-batch dropped remainders and CLM
shift. Compare only methods sharing the same workload config. A loss retained
from an unsuccessful run is visible but excluded from comparative plots.

The reporter includes all 12 expected rows, with null missing values. Status
(`completed`, `failed`, `oom`, `running`, `incomplete`, `missing`) is separate
from measurement validity. Complete comparisons require matching manifests,
exactly four valid rank profiles, the full 50+200 budget, finite loss/timing,
matching effective settings and corrected accounting. Unsupported legacy
measurements are flagged, never silently considered complete.

## Reports and tests

- [plot_qwen_resource_screen.ipynb](../notebooks/plot_qwen_resource_screen.ipynb):
  all 12 outcome rows, four separate workload panels, measured and
  including-warmup peaks, state/scratch/union columns, within-cell losses and
  relative times, JSON/CSV exports.
- [audit_qwen_resource_screen.ipynb](../notebooks/audit_qwen_resource_screen.ipynb):
  exact configs/commands, defaults, observed dtypes and accounting definitions;
  planned commands are distinguished from recorded executions.
- Reports default to the repository's configured output roots. Set
  `QWEN_RESOURCE_SCREEN_OUTPUT_BASE` to a different prefix if results were
  launched with `--output-base`. Exports go to `plots/qwen_resource_screen` or
  `QWEN_RESOURCE_SCREEN_REPORT_DIR`.
- [qwen_resource_screen_report.py](../scripts/qwen_resource_screen_report.py)
  provides a stdlib-only read-only loader shared by reports and resume checks.

The historical resource notebook was not edited by this implementation. Any
existing/local user edits to it are preserved, not reverted.

Validation command (no Qwen download/training):

```bash
conda activate oplora
python -m pytest -q tests/test_qwen_resource_screen.py tests/test_qwen_resource_screen_notebooks.py tests/test_optimizer_resource_accounting.py tests/test_runtime_profiler.py tests/test_hf_adapter_utils.py tests/test_profile_benchmark_harness.py
bash -n slurm/qwen-resource-screen-4gpu.sh
```

Tests cover fixed metric rank initialization at both adapter ranks, inherited
defaults, all 12 dry-run commands, OOM continuation/retry archival, rank maxima,
sequence-dependent throughput, failure/incomplete/legacy accounting and
descriptor/storage aliases. Mocked CUDA counters verify a larger warmup peak
does not replace measured-only peaks. CPU tests run on the login node;
CUDA-conditional tests require a GPU. Actual four-GPU hardware performance
must be measured by the Slurm run; no synthetic values are experiment results.

Validated locally: **97 passed, 2 skipped** (CUDA unavailable on the login node),
plus successful shell syntax and patch-whitespace checks. Both report notebooks
were exercised against isolated missing/completed/failed/OOM fixtures. The
manually executed audit also exported 12 expected rows, all currently missing;
running the notebook does not launch the training experiment.