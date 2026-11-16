"""성능 실험 실행: 설정 파일 하나 → 반복 실행 → 결과 CSV + 환경 JSON (docs/05_실험계획.md).

    configs/experiments/X1.yaml
        └─▶ 반복 1 ─ (쉬기) ─ 반복 2 ─ (쉬기) ─ 반복 3
              각 반복: GPU 샘플러를 켜고 파이프라인을 한 번 돌림
        └─▶ results/bench/X1.csv          반복마다 한 줄 (docs/05 6절의 열)
            results/bench/X1.env.json     실행 환경
            results/bench/X1.detail.json  반복별 정합성 정보(ID 수·이벤트 수)와 온도 제한 의심 여부
            results/bench/summary.csv     run_id마다 중앙값과 CV

결과는 측정 근거라서, 같은 run_id의 CSV가 이미 있으면 덮어쓰지 않고 멈춰요 (overwrite=True로만 덮어써요).
"""

from __future__ import annotations

import csv
import gc
import json
import time
from pathlib import Path

from rp_plus.bench.env import collect_env, write_env_json
from rp_plus.bench.gpu_sampler import GpuSampler, check_samples, summarize
from rp_plus.bench.timer import cv, median
from rp_plus.config import ExperimentConfig, load_event_params, load_experiment, load_streams

# 결과 CSV의 열 (docs/05 6절). 순서도 문서와 같아요.
RESULT_COLUMNS = (
    "run_id", "repeat", "pipeline", "n_streams", "model", "imgsz", "half", "batch_size", "analysis_fps",
    "frames", "wall_sec", "throughput_fps", "per_stream_fps", "rtf",
    "lat_p50_ms", "lat_p95_ms", "qwait_p95_ms", "decode_ms_mean",
    "gpu_util_mean", "gpu_util_max", "vram_peak_mb", "sm_clock_mean", "sm_clock_min", "temp_max", "power_mean",
    "power_mode", "gpu_name", "driver", "torch", "ultralytics", "commit", "timestamp",
)
SUMMARY_COLUMNS = (
    "run_id", "pipeline", "n_streams", "model", "imgsz", "half", "batch_size", "repeats",
    "throughput_fps_median", "throughput_cv", "rtf_median", "lat_p50_ms_median", "lat_p95_ms_median",
    "qwait_p95_ms_median", "decode_ms_mean_median", "gpu_util_mean_median", "vram_peak_mb_max", "temp_max",
    "power_mode", "gpu_name",
)


def build_row(exp: ExperimentConfig, repeat: int, run_summary: dict, gpu: dict, env: dict, timestamp: str) -> dict:
    """반복 한 번의 결과를 CSV 한 줄(dict)로 만들어요."""
    row = {
        "run_id": exp.run_id, "repeat": repeat, "model": exp.model, "imgsz": exp.imgsz, "half": exp.half,
        "batch_size": exp.batch_size, "power_mode": exp.power_mode,
        "gpu_name": env.get("gpu_name"), "driver": env.get("driver"), "torch": env.get("torch"),
        "ultralytics": env.get("ultralytics"), "commit": env.get("git_commit"), "timestamp": timestamp,
    }
    row.update({key: run_summary.get(key) for key in (
        "pipeline", "n_streams", "analysis_fps", "frames", "wall_sec", "throughput_fps", "per_stream_fps", "rtf",
        "lat_p50_ms", "lat_p95_ms", "qwait_p95_ms", "decode_ms_mean")})
    row.update({key: gpu.get(key) for key in (
        "gpu_util_mean", "gpu_util_max", "vram_peak_mb", "sm_clock_mean", "sm_clock_min", "temp_max", "power_mean")})
    return row


def run_experiment(config_path, repo, out_dir=None, overwrite: bool = False,
                   sleep=time.sleep, log=print) -> list[dict]:
    """실험 설정 파일 하나를 반복 실행하고 결과 파일을 저장해요. 반복별 결과 줄 목록을 돌려줘요."""
    repo = Path(repo)
    out_dir = Path(out_dir) if out_dir is not None else repo / "results" / "bench"
    exp = load_experiment(config_path)
    csv_path = out_dir / f"{exp.run_id}.csv"
    if csv_path.exists() and not overwrite:
        raise FileExistsError(f"{csv_path}가 이미 있어요. 측정 결과를 덮어쓰려면 overwrite를 켜세요")

    specs = load_streams(repo / "configs" / "streams.yaml").streams
    missing = [sid for sid in exp.streams if sid not in specs]
    if missing:
        raise KeyError(f"streams.yaml에 없는 Stream이에요: {', '.join(missing)}")
    params = load_event_params(repo / "configs" / "events.yaml") if exp.events_enabled else None
    runner = _runner(exp.pipeline)

    env = collect_env(config=str(config_path), power_mode=exp.power_mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_env_json(out_dir / f"{exp.run_id}.env.json", env)

    rows, details = [], []
    for repeat in range(1, exp.repeats + 1):
        if repeat > 1 and exp.cooldown_sec > 0:
            log(f"[{exp.run_id}] {exp.cooldown_sec:.0f}초 쉬는 중 (온도 관리)")
            sleep(exp.cooldown_sec)

        timestamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        with GpuSampler(interval_ms=500, device=_device_index(exp.device)) as sampler:
            result = runner(exp, specs, repo, params)
        check_samples(sampler.samples)             # GPU 값이 비었으면 여기서 바로 멈춰요
        gpu = summarize(sampler.samples)

        row = build_row(exp, repeat, result.summary(), gpu, env, timestamp)
        rows.append(row)
        details.append({
            "repeat": repeat,
            "consistency": result.consistency(),
            "sm_clock_drop_pct": gpu["sm_clock_drop_pct"],
            "throttle_suspected": gpu["throttle_suspected"],
            "n_gpu_samples": gpu["n_samples"],
        })
        log(f"[{exp.run_id}] 반복 {repeat}/{exp.repeats}: {_fmt(row['throughput_fps'])} FPS, "
            f"RTF {_fmt(row['rtf'], 2)}, 지연 P95 {_fmt(row['lat_p95_ms'])} ms, 최고 {_fmt(row['temp_max'], 0)}°C")
        if gpu["throttle_suspected"]:
            log(f"  주의: SM 클럭이 {gpu['sm_clock_drop_pct']:.0f}% 떨어졌어요. 온도 제한이 의심돼요 (쉬는 시간을 늘려 다시 재세요)")

        del result
        _free_gpu_memory()

    _write_csv(csv_path, RESULT_COLUMNS, rows)
    with (out_dir / f"{exp.run_id}.detail.json").open("w", encoding="utf-8") as f:
        json.dump(details, f, ensure_ascii=False, indent=2)
    write_summary(out_dir)

    spread = cv([r["throughput_fps"] for r in rows if r["throughput_fps"] is not None])
    if spread is not None:
        log(f"[{exp.run_id}] 처리량 CV {spread * 100:.1f}%" + (" (5% 초과: 원인을 확인하세요)" if spread > 0.05 else ""))
    return rows


def write_summary(bench_dir) -> list[dict]:
    """bench_dir의 모든 <run_id>.csv를 읽어 summary.csv(run_id마다 중앙값과 CV)를 다시 만들어요."""
    bench_dir = Path(bench_dir)
    summary = []
    for path in sorted(bench_dir.glob("*.csv")):
        if path.name == "summary.csv" or path.name.startswith("profiler_"):
            continue
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows or "throughput_fps" not in rows[0]:
            continue
        first = rows[0]
        throughput = _numbers(rows, "throughput_fps")
        summary.append({
            "run_id": first["run_id"], "pipeline": first["pipeline"], "n_streams": first["n_streams"],
            "model": first["model"], "imgsz": first["imgsz"], "half": first["half"],
            "batch_size": first["batch_size"], "repeats": len(rows),
            "throughput_fps_median": _median(throughput),
            "throughput_cv": cv(throughput),
            "rtf_median": _median(_numbers(rows, "rtf")),
            "lat_p50_ms_median": _median(_numbers(rows, "lat_p50_ms")),
            "lat_p95_ms_median": _median(_numbers(rows, "lat_p95_ms")),
            "qwait_p95_ms_median": _median(_numbers(rows, "qwait_p95_ms")),
            "decode_ms_mean_median": _median(_numbers(rows, "decode_ms_mean")),
            "gpu_util_mean_median": _median(_numbers(rows, "gpu_util_mean")),
            "vram_peak_mb_max": max(_numbers(rows, "vram_peak_mb"), default=None),
            "temp_max": max(_numbers(rows, "temp_max"), default=None),
            "power_mode": first["power_mode"], "gpu_name": first["gpu_name"],
        })
    _write_csv(bench_dir / "summary.csv", SUMMARY_COLUMNS, summary)
    return summary


# ---------- X0 정합성 비교 ----------

CONSISTENCY_COLUMNS = ("stream_id", "item", "a", "b", "diff", "diff_pct")
CONSISTENCY_ITEMS = ("track_ids", "E1", "E2", "E1E2", "C1")


def compare_consistency(detail_a: list[dict], detail_b: list[dict]) -> list[dict]:
    """두 실행의 Stream별 고유 ID 수와 이벤트 수를 나란히 놓아요 (docs/05의 X0).

    detail_a, detail_b는 <run_id>.detail.json 의 내용이고, 첫 번째 반복을 비교해요.
    줄마다: stream_id, item(track_ids/E1/E2/E1E2/C1), a, b, diff(b − a), diff_pct(a 기준 %).
    "비슷한가"의 판단은 사람이 해요. 이 함수는 숫자만 보여 줘요.
    """
    cons_a, cons_b = detail_a[0]["consistency"], detail_b[0]["consistency"]
    rows = []
    for stream_id in sorted(set(cons_a) | set(cons_b)):
        a, b = cons_a.get(stream_id), cons_b.get(stream_id)
        for item in CONSISTENCY_ITEMS:
            value_a, value_b = _consistency_value(a, item), _consistency_value(b, item)
            diff = None if value_a is None or value_b is None else value_b - value_a
            diff_pct = None
            if diff is not None:
                diff_pct = 0.0 if diff == 0 else (abs(diff) / value_a * 100.0 if value_a else None)
            rows.append({"stream_id": stream_id, "item": item, "a": value_a, "b": value_b,
                         "diff": diff, "diff_pct": diff_pct})
    return rows


def compare_runs(bench_dir, run_a: str, run_b: str, out_path=None) -> list[dict]:
    """results/bench 의 두 run_id를 비교해 CSV로 저장하고, 비교 줄 목록을 돌려줘요."""
    bench_dir = Path(bench_dir)
    details = []
    for run_id in (run_a, run_b):
        path = bench_dir / f"{run_id}.detail.json"
        if not path.is_file():
            raise FileNotFoundError(f"{path}가 없어요. 먼저 run_experiment로 {run_id}를 실행하세요")
        details.append(json.loads(path.read_text(encoding="utf-8")))
    rows = compare_consistency(*details)
    _write_csv(Path(out_path) if out_path else bench_dir / f"consistency_{run_a}_vs_{run_b}.csv",
               CONSISTENCY_COLUMNS, rows)
    return rows


def _consistency_value(stream: dict | None, item: str) -> int | None:
    """Stream이 그 실행에 없으면 None, 있는데 그 이벤트가 한 건도 없으면 0."""
    if stream is None:
        return None
    if item == "track_ids":
        return stream["n_track_ids"]
    return stream["n_events"].get(item, 0)


# ---------- 내부 도구 ----------

def _runner(pipeline: str):
    if pipeline == "baseline":
        from rp_plus.pipeline.baseline import run_baseline
        return run_baseline
    from rp_plus.pipeline.batched import run_batched
    return run_batched


def _device_index(device) -> int:
    try:
        return int(device)
    except (TypeError, ValueError):
        return 0


def _free_gpu_memory() -> None:
    """반복 사이에 모델이 쓰던 GPU 메모리를 돌려줘요. 다음 반복의 VRAM 최대값이 섞이지 않게요."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _numbers(rows: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in rows if r.get(key) not in (None, "")]


def _median(values: list[float]) -> float | None:
    return median(values) if values else None


def _fmt(value, digits: int = 1) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def _write_csv(path: Path, columns, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(["" if row.get(c) is None else
                             (f"{row[c]:.4f}" if isinstance(row[c], float) else row[c]) for c in columns])
