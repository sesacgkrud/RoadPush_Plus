"""Baseline 파이프라인: Stream을 번갈아 읽고, Stream마다 따로 둔 모델로 model.track (docs/02 2절).

    한 바퀴(round) = 모든 Stream에서 프레임을 한 장씩:
        S01 읽기 → model_S01.track → 이벤트
        S02 읽기 → model_S02.track → 이벤트
        ...

수업에서 배운 구조 그대로예요. 탐지를 프레임마다 따로(batch 1) 하므로 GPU를 한 번 부를 때마다
드는 준비 시간이 프레임 수만큼 쌓여요. Batched 파이프라인과 비교하는 출발점(B0)이에요.

model.track은 모델 객체 안에 추적기를 하나 들고 있어서, Stream마다 YOLO 객체를 따로 만들어요.
"""

from __future__ import annotations

import time
from pathlib import Path

from rp_plus.bench.timer import ThroughputMeter, sync_gpu
from rp_plus.config import ExperimentConfig, StreamSpec
from rp_plus.eventlog import EventLog
from rp_plus.pipeline.common import (
    FrameRecord, RunResult, build_engines, precision_kwargs, timed_frames, track_result_to_detections,
)


def run_baseline(exp: ExperimentConfig, specs: dict[str, StreamSpec], repo, params: dict | None = None,
                 clock=time.perf_counter) -> RunResult:
    """Baseline을 한 번 돌려요.

    warm-up은 "바퀴" 단위로 세요. 한 바퀴가 Batched의 batch 하나(Stream 수만큼의 프레임)에
    해당해서, 두 파이프라인이 같은 수의 프레임을 warm-up으로 빼게 돼요.
    """
    from ultralytics import YOLO

    repo = Path(repo)
    stream_ids = list(exp.streams)
    models = {sid: YOLO(exp.model) for sid in stream_ids}          # Stream마다 모델 = 추적기 따로
    engines = build_engines(exp, repo, params)
    sources = {sid: timed_frames(specs[sid], repo, exp.analysis_fps, exp.measure_sec, clock) for sid in stream_ids}
    tracker_path = str(repo / exp.tracker)

    result = RunResult(pipeline="baseline", n_streams=len(stream_ids), analysis_fps=exp.analysis_fps,
                       event_logs={sid: EventLog() for sid in engines},
                       track_ids={sid: set() for sid in stream_ids})
    meter = ThroughputMeter(warmup_batches=exp.warmup_batches, clock=clock)
    if exp.warmup_batches == 0:
        meter.start()
    last_ts: dict[str, float] = {}

    active = list(stream_ids)
    while active:
        n_in_round = 0
        measuring = not meter.in_warmup
        for sid in list(active):
            item = next(sources[sid], None)
            if item is None:
                active.remove(sid)                                  # 이 Stream은 끝
                continue
            frame_idx, ts, frame, decode_ms, t_read = item
            record = FrameRecord(sid, frame_idx, ts, decode_ms, t_read, t_dequeue=t_read, measured=measuring)

            tracked = models[sid].track(
                frame, persist=True, tracker=tracker_path, classes=list(exp.classes), imgsz=exp.imgsz,
                conf=exp.conf, device=exp.device, verbose=False, **precision_kwargs(exp.half),
            )[0]
            sync_gpu()
            record.t_infer_end = clock()

            dets = track_result_to_detections(tracked)
            result.track_ids[sid].update(d.track_id for d in dets)
            if sid in engines:
                result.event_logs[sid].add(engines[sid].update(frame_idx, ts, dets))
            record.t_event_end = clock()

            result.records.append(record)
            last_ts[sid] = ts
            n_in_round += 1
        if n_in_round:
            meter.add_batch(n_in_round)
    meter.stop()

    for sid, engine in engines.items():
        if sid in last_ts:
            result.event_logs[sid].add(engine.finish(last_ts[sid]))
    result.frames = meter.frames
    result.wall_sec = meter.wall_sec or 0.0
    return result
