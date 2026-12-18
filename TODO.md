# TODO

- [ ] **7B/8B scale & instruction-tuning benchmark:** Add a reproducible 7B/8B experiment (e.g., `Qwen/Qwen2.5-7B` or `Llama-3.1-8B` at $r \in \{16, 32\}$ on instruction tuning / downstream tasks) comparing `LoRA + AdamW` against `F-PSILoRA` ($r_f=0$ and fixed $r_f=8$) on task metrics, peak allocated CUDA memory, persistent optimizer state, and step time.
- [ ] **`LoRA + AdaFactor` baseline:** Add `LoRA + AdaFactor` to the `RoBERTa-base` GLUE and `Qwen2.5-1.5B` WikiText-103 benchmark scripts for a direct matched-state ($d_{\mathrm{in}} + d_{\mathrm{out}}$) comparison against diagonal `F-PSILoRA` ($r_f=0$).
- [ ] **Memory-efficient gradient accumulation:** Eliminate linear $(\mathbf{X}_t, \mathbf{S}_t)$ hook-cache growth across microbatches during gradient accumulation (e.g., streaming microbatch thin projections and curvature statistics without degrading update quality).
