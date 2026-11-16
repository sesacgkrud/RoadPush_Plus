"""Profiler 도구 테스트 (M4-7). 표 계산은 GPU 없이, 실제 기록은 `pytest -m gpu`로 확인해요."""

import csv
from pathlib import Path
from types import SimpleNamespace

import pytest

from rp_plus.bench.profiler import COMPARE_COLUMNS, PROFILE_COLUMNS, TOTAL, compare_profiles, profile_table
from rp_plus.config import ExperimentConfig

EXP = ExperimentConfig(
    run_id="B0", pipeline="baseline", streams=("S01", "S02"), analysis_fps=10, measure_sec=60, warmup_batches=30,
    repeats=3, model="yolo11n.pt", imgsz=640, half=False, batch_size=1, classes=(0, 2),
    tracker="configs/trackers/bytetrack.yaml", events_enabled=True, cooldown_sec=60,
)


def op(key, count, cpu_us, cuda_us):
    return SimpleNamespace(key=key, count=count, self_cpu_time_total=cpu_us, self_device_time_total=cuda_us)


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_profile_table_has_total_first_then_biggest_ops():
    events = [op("aten::conv2d", 100, 30_000, 50_000), op("aten::cat", 40, 5_000, 2_000),
              op("cudaLaunchKernel", 500, 60_000, 0), op("nothing", 3, 0, 0)]
    rows = profile_table(events, EXP, n_batches=20, frames=40)
    assert [r["name"] for r in rows] == [TOTAL, "aten::conv2d", "cudaLaunchKernel", "aten::cat"]   # 시간 0은 뺌
    total = rows[0]
    assert total["self_cpu_ms"] == pytest.approx(95.0) and total["self_cuda_ms"] == pytest.approx(52.0)
    assert total["self_cpu_ms_per_frame"] == pytest.approx(95.0 / 40)
    conv = rows[1]
    assert conv["self_cuda_pct"] == pytest.approx(50 / 52 * 100)
    assert conv["run_id"] == "B0" and conv["frames"] == 40 and conv["n_batches"] == 20
    assert set(conv) == set(PROFILE_COLUMNS)


def test_profile_table_keeps_only_top_ops():
    events = [op(f"op{i}", 1, 1000 * (i + 1), 0) for i in range(50)]
    rows = profile_table(events, EXP, n_batches=1, frames=1, top=5)
    assert len(rows) == 6 and rows[1]["name"] == "op49"
    assert rows[0]["self_cpu_ms"] == pytest.approx(sum(range(1, 51)))      # 합계는 잘라내기 전 전체


def write_profile(bench_dir, run_id, rows):
    with (bench_dir / f"profiler_{run_id}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PROFILE_COLUMNS, restval="")
        writer.writeheader()
        for name, cpu, cuda in rows:
            writer.writerow({"run_id": run_id, "name": name, "self_cpu_ms_per_frame": cpu,
                             "self_cuda_ms_per_frame": cuda})


def test_compare_profiles_joins_by_op_name(tmp_path):
    write_profile(tmp_path, "B0", [(TOTAL, 9.0, 3.0), ("aten::conv2d", 4.0, 2.5), ("only_in_b0", 1.0, 0.0)])
    write_profile(tmp_path, "X1", [(TOTAL, 3.0, 2.8), ("aten::conv2d", 1.2, 2.4)])
    rows = compare_profiles(tmp_path, "B0", "X1")
    assert [r["name"] for r in rows] == [TOTAL, "aten::conv2d", "only_in_b0"]
    assert rows[0]["a_self_cpu_ms_per_frame"] == 9.0 and rows[0]["b_self_cpu_ms_per_frame"] == 3.0
    assert rows[2]["b_self_cpu_ms_per_frame"] is None                      # 한쪽에만 있는 연산
    saved = read_csv(tmp_path / "profiler_B0_vs_X1.csv")
    assert list(saved[0]) == list(COMPARE_COLUMNS) and saved[2]["b_self_cpu_ms_per_frame"] == ""


def test_compare_profiles_missing_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="profiler_B0"):
        compare_profiles(tmp_path, "B0", "X1")


@pytest.mark.gpu
def test_profile_both_pipelines_on_toy_videos(toy_repo, params, tmp_path):
    from rp_plus.bench.profiler import profile_experiment
    from test_experiment import prepare_toy_experiment

    for pipeline, run_id in (("baseline", "TOYPB"), ("batched", "TOYPX")):
        repo, config = prepare_toy_experiment(toy_repo, params, pipeline, run_id, repeats=1)
        rows = profile_experiment(config, repo, out_dir=tmp_path, n_batches=10, warmup_batches=5)
        total = rows[0]
        assert total["name"] == TOTAL and total["n_batches"] == 10 and total["frames"] == 20
        assert total["self_cpu_ms"] > 0 and total["self_cuda_ms"] > 0      # CPU·GPU 시간이 둘 다 기록돼요
        assert any("conv" in r["name"] for r in rows[1:])
        assert read_csv(tmp_path / f"profiler_{run_id}.csv")[0]["name"] == TOTAL

    compared = compare_profiles(tmp_path, "TOYPB", "TOYPX")
    assert compared[0]["name"] == TOTAL
    assert compared[0]["a_self_cpu_ms_per_frame"] > 0 and compared[0]["b_self_cpu_ms_per_frame"] > 0
