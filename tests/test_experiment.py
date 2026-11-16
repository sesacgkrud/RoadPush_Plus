"""실험 실행(experiment.py) 테스트.

앞쪽은 GPU 없이 결과 줄·요약표 계산만 보고, gpu 표시 테스트는 가짜 영상 2개로
설정 파일 → 반복 실행 → 결과 파일까지 실제로 돌려요 (`pytest -m gpu`).
"""

import csv
import json
from pathlib import Path

import pytest
import yaml

from rp_plus.config import ExperimentConfig
from rp_plus.experiment import RESULT_COLUMNS, SUMMARY_COLUMNS, build_row, write_summary

# docs/05 6절에 적힌 열 목록 그대로.
DOCS_COLUMNS = ("run_id, repeat, pipeline, n_streams, model, imgsz, half, batch_size, analysis_fps, frames, "
                "wall_sec, throughput_fps, per_stream_fps, rtf, lat_p50_ms, lat_p95_ms, qwait_p95_ms, "
                "decode_ms_mean, gpu_util_mean, gpu_util_max, vram_peak_mb, sm_clock_mean, sm_clock_min, "
                "temp_max, power_mean, power_mode, gpu_name, driver, torch, ultralytics, commit, timestamp")

EXP = ExperimentConfig(
    run_id="X1", pipeline="batched", streams=("S01", "S02"), analysis_fps=10, measure_sec=60, warmup_batches=30,
    repeats=3, model="yolo11n.pt", imgsz=640, half=False, batch_size=2, classes=(0, 2),
    tracker="configs/trackers/bytetrack.yaml", events_enabled=True, cooldown_sec=60,
    power_mode="Extreme Performance",
)


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_result_columns_match_docs_05():
    assert list(RESULT_COLUMNS) == DOCS_COLUMNS.split(", ")


def test_build_row_fills_every_column():
    run_summary = {"pipeline": "batched", "n_streams": 2, "analysis_fps": 10, "frames": 1140, "wall_sec": 19.0,
                   "throughput_fps": 60.0, "per_stream_fps": 30.0, "rtf": 3.0, "lat_p50_ms": 15.0,
                   "lat_p95_ms": 22.0, "qwait_p95_ms": 6.0, "decode_ms_mean": 2.5}
    gpu = {"gpu_util_mean": 55.0, "gpu_util_max": 80.0, "vram_peak_mb": 1200.0, "sm_clock_mean": 2000.0,
           "sm_clock_min": 1950.0, "temp_max": 71.0, "power_mean": 85.0, "throttle_suspected": False}
    env = {"gpu_name": "NVIDIA GeForce RTX 4060 Laptop GPU", "driver": "616.92", "torch": "2.15.0+cu132",
           "ultralytics": "8.4.215", "git_commit": "abc123"}
    row = build_row(EXP, 2, run_summary, gpu, env, "2026-11-16T15:00:00+0900")
    assert set(row) == set(RESULT_COLUMNS)
    assert row["run_id"] == "X1" and row["repeat"] == 2 and row["commit"] == "abc123"
    assert row["power_mode"] == "Extreme Performance"
    assert row["throughput_fps"] == 60.0 and row["vram_peak_mb"] == 1200.0


def write_run(bench_dir, run_id, throughputs, pipeline="batched"):
    rows = [{"run_id": run_id, "repeat": i + 1, "pipeline": pipeline, "n_streams": 4, "model": "yolo11n.pt",
             "imgsz": 640, "half": False, "batch_size": 4, "throughput_fps": fps, "rtf": fps / 40,
             "lat_p50_ms": 10 + i, "lat_p95_ms": 20 + i, "qwait_p95_ms": 5, "decode_ms_mean": 2,
             "gpu_util_mean": 50, "vram_peak_mb": 1000 + i * 100, "temp_max": 60 + i,
             "power_mode": "Extreme Performance", "gpu_name": "RTX"} for i, fps in enumerate(throughputs)]
    with (bench_dir / f"{run_id}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS, restval="")
        writer.writeheader()
        writer.writerows(rows)


def test_summary_has_median_and_cv_per_run(tmp_path):
    write_run(tmp_path, "B0", [30.0, 33.0, 27.0], pipeline="baseline")
    write_run(tmp_path, "X1", [90.0, 100.0, 110.0])
    summary = {s["run_id"]: s for s in write_summary(tmp_path)}
    assert summary["B0"]["throughput_fps_median"] == pytest.approx(30.0)
    assert summary["B0"]["throughput_cv"] == pytest.approx(0.1)
    assert summary["X1"]["throughput_fps_median"] == pytest.approx(100.0)
    assert summary["X1"]["rtf_median"] == pytest.approx(2.5)
    assert summary["X1"]["vram_peak_mb_max"] == 1200.0 and summary["X1"]["temp_max"] == 62.0
    assert summary["X1"]["repeats"] == 3

    saved = read_csv(tmp_path / "summary.csv")
    assert list(saved[0]) == list(SUMMARY_COLUMNS)
    assert [r["run_id"] for r in saved] == ["B0", "X1"]


def test_summary_can_be_rebuilt_and_skips_itself(tmp_path):
    write_run(tmp_path, "X1", [90.0, 100.0, 110.0])
    write_summary(tmp_path)
    assert [s["run_id"] for s in write_summary(tmp_path)] == ["X1"]      # summary.csv 자신은 읽지 않아요


# ---------- X0 정합성 비교 ----------

def detail(**streams):
    return [{"repeat": 1, "consistency": streams}]


def test_compare_consistency_identical_runs():
    from rp_plus.experiment import compare_consistency

    same = {"S01": {"n_track_ids": 12, "n_events": {"E1": 3, "C1": 20}}}
    rows = compare_consistency(detail(**same), detail(**same))
    assert [r["item"] for r in rows] == ["track_ids", "E1", "E2", "E1E2", "C1"]
    assert all(r["diff"] == 0 and r["diff_pct"] == 0.0 for r in rows)
    assert next(r for r in rows if r["item"] == "E2")["a"] == 0       # 없는 이벤트는 0건으로 봐요


def test_compare_consistency_shows_differences():
    from rp_plus.experiment import compare_consistency

    a = detail(S01={"n_track_ids": 20, "n_events": {"E1": 4, "C1": 10}},
               S02={"n_track_ids": 5, "n_events": {}})
    b = detail(S01={"n_track_ids": 22, "n_events": {"E1": 3, "E2": 1, "C1": 10}},
               S02={"n_track_ids": 5, "n_events": {}})
    rows = {(r["stream_id"], r["item"]): r for r in compare_consistency(a, b)}
    assert rows[("S01", "track_ids")]["diff"] == 2
    assert rows[("S01", "track_ids")]["diff_pct"] == pytest.approx(10.0)
    assert rows[("S01", "E1")]["diff"] == -1 and rows[("S01", "E1")]["diff_pct"] == pytest.approx(25.0)
    assert rows[("S01", "E2")]["diff"] == 1 and rows[("S01", "E2")]["diff_pct"] is None   # 0건 기준이라 % 없음
    assert rows[("S01", "C1")]["diff"] == 0
    assert all(rows[("S02", item)]["diff"] == 0 for item in ("track_ids", "E1", "E2", "E1E2", "C1"))


def test_compare_consistency_stream_missing_on_one_side():
    from rp_plus.experiment import compare_consistency

    a = detail(S01={"n_track_ids": 3, "n_events": {}})
    b = detail(S01={"n_track_ids": 3, "n_events": {}}, S02={"n_track_ids": 7, "n_events": {}})
    rows = {(r["stream_id"], r["item"]): r for r in compare_consistency(a, b)}
    assert rows[("S02", "track_ids")] == {"stream_id": "S02", "item": "track_ids", "a": None, "b": 7,
                                           "diff": None, "diff_pct": None}


def test_compare_runs_reads_files_and_saves_csv(tmp_path):
    from rp_plus.experiment import CONSISTENCY_COLUMNS, compare_runs

    for run_id, n in (("X0_baseline", 12), ("X0_batched", 13)):
        (tmp_path / f"{run_id}.detail.json").write_text(
            json.dumps(detail(S01={"n_track_ids": n, "n_events": {"E1": 2}})), encoding="utf-8")
    rows = compare_runs(tmp_path, "X0_baseline", "X0_batched")
    saved = read_csv(tmp_path / "consistency_X0_baseline_vs_X0_batched.csv")
    assert list(saved[0]) == list(CONSISTENCY_COLUMNS)
    assert saved[0]["a"] == "12" and saved[0]["b"] == "13" and saved[0]["diff"] == "1"
    assert len(rows) == len(saved) == 5


def test_compare_runs_missing_file_is_reported(tmp_path):
    from rp_plus.experiment import compare_runs

    with pytest.raises(FileNotFoundError, match="X0_baseline"):
        compare_runs(tmp_path, "X0_baseline", "X0_batched")


def test_summary_ignores_consistency_csv(tmp_path):
    from rp_plus.experiment import compare_runs

    write_run(tmp_path, "X1", [90.0, 100.0, 110.0])
    for run_id in ("A", "B"):
        (tmp_path / f"{run_id}.detail.json").write_text(
            json.dumps(detail(S01={"n_track_ids": 1, "n_events": {}})), encoding="utf-8")
    compare_runs(tmp_path, "A", "B")
    assert [s["run_id"] for s in write_summary(tmp_path)] == ["X1"]


# ---------- 실제로 돌려 보기 ----------

def prepare_toy_experiment(toy_repo, params, pipeline, run_id, repeats=2):
    repo, specs = toy_repo
    streams = {"analysis_fps": 10, "streams": [
        {"id": s.id, "path": s.path, "source_fps": s.source_fps, "clip": list(s.clip), "split_at": s.split_at}
        for s in specs.values()]}
    (repo / "configs" / "streams.yaml").write_text(yaml.safe_dump(streams), encoding="utf-8")
    (repo / "configs" / "events.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
    exp = {"run_id": run_id, "pipeline": pipeline, "streams": ["T01", "T02"], "analysis_fps": 10,
           "measure_sec": 4, "warmup_batches": 5, "repeats": repeats, "model": "yolo11n.pt", "imgsz": 640,
           "half": False, "batch_size": 2, "classes": [0, 1, 2, 3, 5, 7], "tracker": "bytetrack",
           "events_enabled": True, "cooldown_sec": 7, "power_mode": "test (측정 아님)"}
    path = repo / "configs" / f"{run_id}.yaml"
    path.write_text(yaml.safe_dump(exp, allow_unicode=True), encoding="utf-8")
    return repo, path


@pytest.mark.gpu
def test_run_experiment_end_to_end(toy_repo, params, tmp_path):
    from rp_plus.experiment import run_experiment

    repo, config = prepare_toy_experiment(toy_repo, params, "batched", "TOYX")
    slept, lines = [], []
    rows = run_experiment(config, repo, out_dir=tmp_path, sleep=slept.append, log=lines.append)

    assert slept == [7]                                   # 반복 사이에만 쉬어요 (2회 반복 → 1번)
    assert [r["repeat"] for r in rows] == [1, 2]

    saved = read_csv(tmp_path / "TOYX.csv")
    assert list(saved[0]) == list(RESULT_COLUMNS)
    for row in saved:
        assert row["pipeline"] == "batched" and row["frames"] == "70"
        assert float(row["throughput_fps"]) > 0 and float(row["rtf"]) > 0
        # GPU 샘플러 값이 비어 있지 않아요 (쉼표가 빠지면 여기가 통째로 비어요).
        for key in ("gpu_util_mean", "vram_peak_mb", "sm_clock_mean", "temp_max", "power_mean"):
            assert row[key] != "", key
        assert "RTX 4060" in row["gpu_name"] and row["ultralytics"] and row["timestamp"]

    env = json.loads((tmp_path / "TOYX.env.json").read_text(encoding="utf-8"))
    assert env["power_mode"] == "test (측정 아님)" and env["config"].endswith("TOYX.yaml")
    detail = json.loads((tmp_path / "TOYX.detail.json").read_text(encoding="utf-8"))
    assert len(detail) == 2 and set(detail[0]["consistency"]) == {"T01", "T02"}
    assert detail[0]["consistency"] == detail[1]["consistency"]      # 같은 입력이면 반복해도 같은 결과
    assert read_csv(tmp_path / "summary.csv")[0]["run_id"] == "TOYX"


@pytest.mark.gpu
def test_x0_flow_two_runs_then_compare_script(toy_repo, params, tmp_path):
    # X0의 전체 흐름: Baseline 실행 → Batched 실행 → 비교 스크립트.
    import subprocess
    import sys

    from rp_plus.experiment import run_experiment

    quiet = dict(sleep=lambda s: None, log=lambda m: None)
    for pipeline, run_id in (("baseline", "TOY0_baseline"), ("batched", "TOY0_batched")):
        repo, config = prepare_toy_experiment(toy_repo, params, pipeline, run_id, repeats=1)
        run_experiment(config, repo, out_dir=tmp_path, **quiet)

    script = Path(__file__).resolve().parents[1] / "scripts" / "compare_consistency.py"
    result = subprocess.run([sys.executable, str(script), "--a", "TOY0_baseline", "--b", "TOY0_batched",
                             "--bench-dir", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "모든 항목이 같아요" in result.stdout
    saved = read_csv(tmp_path / "consistency_TOY0_baseline_vs_TOY0_batched.csv")
    assert {r["stream_id"] for r in saved} == {"T01", "T02"}
    assert all(r["diff"] == "0" for r in saved)


@pytest.mark.gpu
def test_existing_results_are_not_overwritten(toy_repo, params, tmp_path):
    from rp_plus.experiment import run_experiment

    repo, config = prepare_toy_experiment(toy_repo, params, "baseline", "TOYB", repeats=1)
    run_experiment(config, repo, out_dir=tmp_path, sleep=lambda s: None, log=lambda m: None)
    with pytest.raises(FileExistsError, match="TOYB.csv"):
        run_experiment(config, repo, out_dir=tmp_path, sleep=lambda s: None, log=lambda m: None)
    rows = run_experiment(config, repo, out_dir=tmp_path, overwrite=True, sleep=lambda s: None, log=lambda m: None)
    assert len(rows) == 1 and rows[0]["pipeline"] == "baseline"
