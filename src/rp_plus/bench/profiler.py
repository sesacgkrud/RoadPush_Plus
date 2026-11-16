"""torch.profiler로 "시간이 어디에 쓰이는지"를 표로 남겨요 (docs/05 4절 Profiler, M4-7).

처리량 숫자는 "얼마나 빨라졌는지"만 말해 줘요. Profiler는 "왜"를 설명하는 근거예요.
연산마다 두 가지 시간을 봐요.
- Self CPU  : 그 연산이 CPU에서 직접 쓴 시간 (GPU에 일을 시키기 위한 준비 포함)
- Self CUDA : 그 연산이 GPU에서 실제로 계산한 시간
가설(수업 3-3): batch 1에서는 GPU 계산보다 CPU의 실행 준비 시간이 대부분이고,
batch로 묶으면 그 준비 시간을 여러 프레임이 나눠 가진다.

여기서는 탐지·추적 부분만 재요 (이벤트 엔진은 torch 연산이 아니라 표에 나오지 않아요).
warm-up batch를 먼저 돌린 뒤 정해진 수의 batch만 기록해요.

확인한 버전: torch 2.15.0 — key_averages()의 항목은 self_cpu_time_total,
self_device_time_total (마이크로초), count 를 가져요.
"""

from __future__ import annotations

import csv
from pathlib import Path

from rp_plus.config import ExperimentConfig, load_experiment, load_streams
from rp_plus.pipeline.common import precision_kwargs, timed_frames

PROFILE_COLUMNS = ("run_id", "pipeline", "batch_size", "n_batches", "frames", "name", "calls",
                   "self_cpu_ms", "self_cuda_ms", "self_cpu_ms_per_frame", "self_cuda_ms_per_frame",
                   "self_cpu_pct", "self_cuda_pct")
COMPARE_COLUMNS = ("name", "a_self_cpu_ms_per_frame", "b_self_cpu_ms_per_frame",
                   "a_self_cuda_ms_per_frame", "b_self_cuda_ms_per_frame")
TOTAL = "(합계)"


def profile_table(events, exp: ExperimentConfig, n_batches: int, frames: int, top: int = 25) -> list[dict]:
    """profiler의 연산별 평균(events)을 표로 바꿔요. 맨 위는 전체 합계, 그 아래는 시간이 큰 순서예요."""
    rows = []
    for event in events:
        cpu_ms = event.self_cpu_time_total / 1000.0
        cuda_ms = getattr(event, "self_device_time_total", 0) / 1000.0
        if cpu_ms <= 0 and cuda_ms <= 0:
            continue
        rows.append({"name": event.key, "calls": event.count, "self_cpu_ms": cpu_ms, "self_cuda_ms": cuda_ms})
    total_cpu = sum(r["self_cpu_ms"] for r in rows)
    total_cuda = sum(r["self_cuda_ms"] for r in rows)
    rows.sort(key=lambda r: r["self_cpu_ms"] + r["self_cuda_ms"], reverse=True)
    rows = [{"name": TOTAL, "calls": sum(r["calls"] for r in rows),
             "self_cpu_ms": total_cpu, "self_cuda_ms": total_cuda}] + rows[:top]
    for row in rows:
        row.update({
            "run_id": exp.run_id, "pipeline": exp.pipeline, "batch_size": exp.batch_size,
            "n_batches": n_batches, "frames": frames,
            "self_cpu_ms_per_frame": row["self_cpu_ms"] / frames if frames else None,
            "self_cuda_ms_per_frame": row["self_cuda_ms"] / frames if frames else None,
            "self_cpu_pct": row["self_cpu_ms"] / total_cpu * 100 if total_cpu else None,
            "self_cuda_pct": row["self_cuda_ms"] / total_cuda * 100 if total_cuda else None,
        })
    return rows


def profile_experiment(config_path, repo, out_dir=None, n_batches: int = 20, warmup_batches: int = 10,
                       top: int = 25) -> list[dict]:
    """실험 설정의 탐지·추적 부분을 n_batches만큼 기록해 results/bench/profiler_<run_id>.csv로 저장해요.

    "batch"의 뜻은 파이프라인과 같아요: Baseline은 한 바퀴(Stream마다 1장씩 model.track),
    Batched는 predict 한 번 + Stream별 추적기.
    """
    import torch
    from torch.profiler import ProfilerActivity, profile
    from ultralytics import YOLO

    repo = Path(repo)
    exp = load_experiment(config_path)
    specs = load_streams(repo / "configs" / "streams.yaml").streams
    stream_ids = list(exp.streams)
    sources = {sid: timed_frames(specs[sid], repo, exp.analysis_fps, exp.measure_sec) for sid in stream_ids}
    kw = dict(classes=list(exp.classes), imgsz=exp.imgsz, conf=exp.conf, device=exp.device, verbose=False,
              **precision_kwargs(exp.half))

    if exp.pipeline == "baseline":
        models = {sid: YOLO(exp.model) for sid in stream_ids}
        tracker_path = str(repo / exp.tracker)

        def step(frames: dict) -> None:
            for sid, frame in frames.items():
                models[sid].track(frame, persist=True, tracker=tracker_path, **kw)
    else:
        from rp_plus.tracking import StreamTrackers

        model = YOLO(exp.model)
        trackers = StreamTrackers(stream_ids, repo / exp.tracker, class_ids=list(exp.classes))

        def step(frames: dict) -> None:
            for sid, output in zip(frames, model.predict(list(frames.values()), **kw)):
                trackers.update(sid, output)

    def next_frames() -> dict | None:
        """모든 Stream에서 한 장씩. 어느 하나라도 끝났으면 None."""
        frames = {}
        for sid in stream_ids:
            item = next(sources[sid], None)
            if item is None:
                return None
            frames[sid] = item[2]
        return frames

    for _ in range(warmup_batches):
        frames = next_frames()
        if frames is None:
            raise ValueError("warm-up을 채우기 전에 영상이 끝났어요 (measure_sec를 늘리거나 warm-up을 줄이세요)")
        step(frames)
    torch.cuda.synchronize()

    done = n_frames = 0
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        while done < n_batches:
            frames = next_frames()      # 영상 읽기도 기록 구간 안이지만, torch 연산이 아니라 표에는 안 나와요
            if frames is None:
                break
            step(frames)
            done += 1
            n_frames += len(frames)
        torch.cuda.synchronize()
    if done == 0:
        raise ValueError("기록할 batch가 없어요 (영상이 너무 짧아요)")

    rows = profile_table(prof.key_averages(), exp, done, n_frames, top=top)
    out_dir = Path(out_dir) if out_dir is not None else repo / "results" / "bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / f"profiler_{exp.run_id}.csv", PROFILE_COLUMNS, rows)
    return rows


def compare_profiles(bench_dir, run_a: str, run_b: str, top: int = 15) -> list[dict]:
    """두 profiler 표를 연산 이름으로 맞대어 프레임당 시간을 비교해요 (예: B0 vs 최종 설정).

    results/bench/profiler_<a>_vs_<b>.csv 로 저장해요. 맨 위 줄은 전체 합계예요.
    """
    bench_dir = Path(bench_dir)
    tables = []
    for run_id in (run_a, run_b):
        path = bench_dir / f"profiler_{run_id}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"{path}가 없어요. 먼저 profile_experiment로 {run_id}를 기록하세요")
        with path.open(newline="", encoding="utf-8") as f:
            tables.append({r["name"]: r for r in csv.DictReader(f)})
    a, b = tables

    def value(table, name, key):
        return float(table[name][key]) if name in table and table[name][key] != "" else None

    names = sorted(set(a) | set(b), key=lambda n: (n != TOTAL, -max(
        (value(a, n, "self_cpu_ms_per_frame") or 0) + (value(a, n, "self_cuda_ms_per_frame") or 0),
        (value(b, n, "self_cpu_ms_per_frame") or 0) + (value(b, n, "self_cuda_ms_per_frame") or 0))))
    rows = [{"name": n,
             "a_self_cpu_ms_per_frame": value(a, n, "self_cpu_ms_per_frame"),
             "b_self_cpu_ms_per_frame": value(b, n, "self_cpu_ms_per_frame"),
             "a_self_cuda_ms_per_frame": value(a, n, "self_cuda_ms_per_frame"),
             "b_self_cuda_ms_per_frame": value(b, n, "self_cuda_ms_per_frame")} for n in names[:top + 1]]
    _write_csv(bench_dir / f"profiler_{run_a}_vs_{run_b}.csv", COMPARE_COLUMNS, rows)
    return rows


def _write_csv(path: Path, columns, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(["" if row.get(c) is None else
                             (f"{row[c]:.4f}" if isinstance(row[c], float) else row[c]) for c in columns])
