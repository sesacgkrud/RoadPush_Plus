"""두 파이프라인(Baseline, Batched)이 같이 쓰는 부분.

- 프레임마다 남기는 시각 기록 (docs/02 6절)
- 실행 결과와 요약 (docs/05 2절의 지표)
- 디코딩 시간을 재며 프레임을 읽는 도구
- model.track 결과를 이벤트 엔진의 Detection으로 바꾸기

두 파이프라인이 같은 기록·같은 요약 계산을 써야 숫자를 나란히 비교할 수 있어요.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rp_plus.bench.timer import latency_summary, rtf
from rp_plus.config import ExperimentConfig, StreamSpec
from rp_plus.eventlog import EventLog
from rp_plus.events import Detection, EventEngine
from rp_plus.video import compute_stride, iter_analysis_frames, probe
from rp_plus.zones import ZoneMap


@dataclass
class FrameRecord:
    """프레임 하나가 파이프라인을 지나간 시각 (초, time.perf_counter 기준).

        t_read ──(큐 대기)──▶ t_dequeue ──(추론)──▶ t_infer_end ──(추적·이벤트)──▶ t_event_end
    """

    stream_id: str
    frame_idx: int
    media_ts: float
    decode_ms: float          # 이 프레임을 읽는 데 걸린 시간 (건너뛴 프레임을 넘기는 시간 포함)
    t_read: float             # 읽기 끝
    t_dequeue: float = 0.0    # GPU 쪽이 꺼낸 시각 (Baseline은 큐가 없어 t_read와 같아요)
    t_infer_end: float = 0.0  # 탐지(·추적) 끝. GPU 동기화 뒤에 찍어요
    t_event_end: float = 0.0  # 이벤트 판정 끝
    measured: bool = False    # warm-up이 끝난 뒤의 프레임인지

    @property
    def latency_ms(self) -> float:
        return (self.t_event_end - self.t_read) * 1000.0

    @property
    def queue_wait_ms(self) -> float:
        return (self.t_dequeue - self.t_read) * 1000.0


@dataclass
class RunResult:
    """파이프라인을 한 번 돌린 결과."""

    pipeline: str
    n_streams: int
    analysis_fps: float
    frames: int = 0                     # 측정 구간에서 처리한 프레임 수
    wall_sec: float = 0.0               # 측정 구간의 길이
    records: list[FrameRecord] = field(default_factory=list)
    event_logs: dict[str, EventLog] = field(default_factory=dict)
    track_ids: dict[str, set[int]] = field(default_factory=dict)    # Stream별로 나온 추적 ID (X0 정합성용)

    def summary(self) -> dict:
        """결과 CSV에 넣을 값 (docs/05 6절의 열 이름). 시각 통계는 측정 구간의 프레임만 써요."""
        measured = [r for r in self.records if r.measured]
        latency = latency_summary([r.latency_ms for r in measured])
        queue = latency_summary([r.queue_wait_ms for r in measured])
        throughput = self.frames / self.wall_sec if self.frames and self.wall_sec > 0 else None
        return {
            "pipeline": self.pipeline,
            "n_streams": self.n_streams,
            "analysis_fps": self.analysis_fps,
            "frames": self.frames,
            "wall_sec": self.wall_sec,
            "throughput_fps": throughput,
            "per_stream_fps": None if throughput is None else throughput / self.n_streams,
            "rtf": None if throughput is None else rtf(throughput, self.n_streams, self.analysis_fps),
            "lat_p50_ms": latency["p50_ms"],
            "lat_p95_ms": latency["p95_ms"],
            "qwait_p95_ms": queue["p95_ms"],
            "decode_ms_mean": float(np.mean([r.decode_ms for r in measured])) if measured else None,
        }

    def consistency(self) -> dict:
        """X0 정합성 비교용: Stream별 고유 ID 수와 이벤트 수."""
        out = {}
        for stream_id in sorted(self.track_ids):
            log = self.event_logs.get(stream_id)
            counts: dict[str, int] = {}
            if log is not None:
                for event in log.events:
                    counts[event["type"]] = counts.get(event["type"], 0) + 1
                counts["C1"] = len(log.counts)
            out[stream_id] = {"n_track_ids": len(self.track_ids[stream_id]), "n_events": counts}
        return out


def timed_frames(spec: StreamSpec, repo, analysis_fps: float, measure_sec: float,
                 clock=time.perf_counter) -> Iterator[tuple[int, float, np.ndarray, float, float]]:
    """Stream의 분석 프레임을 (frame_idx, media_ts, 이미지, decode_ms, t_read)로 돌려줘요.

    사용 구간은 clip의 앞부분 measure_sec 초예요 (docs/05 3절 "같은 프레임").
    decode_ms는 이 프레임을 얻기까지 걸린 시간이라, stride로 건너뛴 프레임을 넘기는 시간도 들어 있어요.
    """
    path = Path(repo) / spec.path
    stride = compute_stride(probe(path).fps, analysis_fps)
    start = spec.clip[0]
    clip = (start, min(spec.clip[1], start + measure_sec))
    frames = iter_analysis_frames(path, stride, clip=clip)
    while True:
        t0 = clock()
        try:
            frame_idx, ts, frame = next(frames)
        except StopIteration:
            return
        t_read = clock()
        yield frame_idx, ts, frame, (t_read - t0) * 1000.0, t_read


def build_engines(exp: ExperimentConfig, repo, params: dict | None) -> dict[str, EventEngine]:
    """events_enabled면 Stream마다 이벤트 엔진을 만들어요. 꺼져 있으면 빈 dict."""
    if not exp.events_enabled:
        return {}
    if params is None:
        raise ValueError("events_enabled인데 이벤트 규칙 값(params)이 없어요")
    zones_dir = Path(repo) / "configs" / "zones"
    return {sid: EventEngine(sid, ZoneMap.load(zones_dir / f"{sid}.json"), params) for sid in exp.streams}


def precision_kwargs(half: bool) -> dict:
    """우리 설정의 half(FP16 여부)를 Ultralytics가 받는 인자로 바꿔요.

    확인한 버전: ultralytics 8.4.215 — `half=` 인자는 폐기 예정이라 경고가 나오고,
    대신 `quantize=16`(FP16)을 써요. FP32는 아무것도 넘기지 않으면 돼요.
    """
    return {"quantize": 16} if half else {}


def track_result_to_detections(result) -> list[Detection]:
    """model.track()의 결과(Results 한 개)를 Detection 목록으로 바꿔요.

    확인한 버전: ultralytics 8.4.215 — 추적된 대상이 없으면 result.boxes.id 는 None.
    """
    boxes = result.boxes
    if boxes.id is None:
        return []
    ids = boxes.id.cpu().numpy()
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy()
    return [
        Detection(track_id=int(i), cls_name=result.names[int(c)], conf=float(s),
                  xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])))
        for i, b, s, c in zip(ids, xyxy, conf, cls)
    ]
