from __future__ import annotations

import json

import pytest

pytest.importorskip("torch")

from runtime_profiler import RuntimeProfiler, RuntimeProfilerConfig


def test_runtime_profiler_emits_expected_schema(tmp_path) -> None:
    output_file = tmp_path / "profile.json"
    csv_file = tmp_path / "profile.csv"

    profiler = RuntimeProfiler(
        RuntimeProfilerConfig(
            enabled=True,
            output_file=str(output_file),
            csv_output_file=str(csv_file),
            warmup_steps=1,
            trace_steps=0,
            profile_name="unit_check",
        )
    )

    profiler.start()
    profiler.start_step(global_step=0)
    profiler.end_step()
    profiler.start_step(global_step=1)
    profiler.end_step()

    report = profiler.finalize()

    assert output_file.exists()
    assert csv_file.exists()

    loaded = json.loads(output_file.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == 1
    assert loaded["num_steps"] == 2
    assert loaded["num_measured_steps"] == 1

    timing_stats = loaded["timings"]["wall_time_s"]
    for stat_key in ("sum", "mean", "min", "max"):
        assert isinstance(timing_stats[stat_key], float)

    memory = loaded["memory"]
    assert isinstance(memory["max_cuda_peak_allocated_bytes"], int)
    assert isinstance(memory["max_cuda_peak_reserved_bytes"], int)

    assert report["profile_name"] == "unit_check"

