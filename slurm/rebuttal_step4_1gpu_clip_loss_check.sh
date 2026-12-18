#!/bin/bash
#SBATCH -p cscc-gpu-p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu-51,gpu-56
#SBATCH --time=04:00:00
#SBATCH --job-name=rebuttal-step4-1gpu-clip-check
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# shellcheck disable=SC1091
source "/home/abdulla.almansoori/projects/OPLoRA/slurm/_rebuttal_common.sh"
verify_or_select_idle_gpus 1

OUT_ROOT="output/rebuttal_qwen_1gpu_clip_loss_check"
mkdir -p "$OUT_ROOT"

for mode in bf16_output factor_norm lora_norm; do
    echo "=== [Step B2.1 Loss Gate] 1,000-step Qwen WikiText check: clip_norm_mode=${mode} ==="
    python scripts/benchmark_qwen_resources.py \
        --output-root "${OUT_ROOT}/${mode}" \
        --methods f_psilora_rf0 \
        --psilora-clip-norm-mode "$mode" \
        --resource-accounting \
        --num-gpus 1 \
        --rank 8 \
        --block-size 1024 \
        --global-batch-size 32 \
        --per-device-train-batch-size 8 \
        --warmup-steps 50 \
        --measured-steps 1000 \
        --seed 0
done

python - "$OUT_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = {}
for mode in ("bf16_output", "factor_norm", "lora_norm"):
    case_dir = root / mode / "f_psilora_rf0"
    res = json.loads((case_dir / "trainer" / "all_results.json").read_text(encoding="utf-8"))
    prof = json.loads((case_dir / "profile.json").read_text(encoding="utf-8"))
    snap = json.loads((case_dir / "resource_snapshot.rank0.json").read_text(encoding="utf-8"))
    rows[mode] = {
        "eval_loss": float(res["eval_loss"]),
        "synchronized_step_mean_s": float(snap["synchronized_step_mean_s"]),
        "peak_allocated_bytes": int(snap["training_including_warmup_peak_allocated_bytes"]),
        "clip_metrics": {
            k: prof.get("metrics", {}).get(k)
            for k in ("clip_time_s", "clip_coef", "clip_total_norm", "clip_active")
        },
    }

ref_loss = rows["bf16_output"]["eval_loss"]
for mode in ("factor_norm", "lora_norm"):
    rows[mode]["eval_loss_delta_vs_bf16_output"] = rows[mode]["eval_loss"] - ref_loss
    rows[mode]["step_time_saved_ms_vs_bf16_output"] = (
        rows["bf16_output"]["synchronized_step_mean_s"] - rows[mode]["synchronized_step_mean_s"]
    ) * 1e3

# Prefer factor_norm (exact TODO formula) if it preserves WikiText eval_loss within 0.005;
# otherwise fall back to lora_norm (also <1 ms/step, avoids sqrt(B) Cauchy-Schwarz over-clipping).
if rows["factor_norm"]["eval_loss_delta_vs_bf16_output"] <= 0.005:
    selected = "factor_norm"
elif rows["lora_norm"]["eval_loss_delta_vs_bf16_output"] <= 0.01:
    selected = "lora_norm"
else:
    selected = "bf16_output"

report = {
    "reference_mode": "bf16_output",
    "selected_clip_mode": selected,
    "modes": rows,
}
(root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
(root / "selected_clip_mode.txt").write_text(selected + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
PY

echo "=== Step 4 (1-GPU Clipping Loss Check) Complete ==="
