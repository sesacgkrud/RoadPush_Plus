"""Batched 파이프라인: 여러 Stream의 프레임을 한 batch로 묶어 탐지하고, Stream별 추적기에 나눠 넣어요.

    Reader 스레드 × Stream 수 ─▶ Frame Queue ─▶ Batch Builder ─▶ model.predict 한 번
        ─▶ 결과를 Stream별로 나눔 ─▶ Stream별 추적기 ─▶ 이벤트 엔진          (docs/02 1·2절)

이 프로젝트에서 새로 만드는 구조예요 (수업 밖 기술: batch 탐지 결과를 Stream별 추적기에 나눠 넣기).
Baseline은 프레임마다 GPU를 따로 부르지만, 여기서는 여러 장을 한 번에 넘겨서
GPU를 한 번 부를 때마다 드는 준비 시간을 여러 프레임이 나눠 가져요.

스레드 구성:
- Reader 스레드: Stream마다 하나. 영상을 읽어 큐에 넣어요. 큐가 가득 차면 기다려요.
- 주 스레드: Batch Builder + GPU 작업 + 추적 + 이벤트. 한 스레드가 순서대로 하므로
  같은 Stream의 프레임은 항상 읽은 순서대로 추적기에 들어가요.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rp_plus.bench.timer import ThroughputMeter, sync_gpu
from rp_plus.config import ExperimentConfig, StreamSpec
from rp_plus.eventlog import EventLog
from rp_plus.pipeline.common import FrameRecord, RunResult, build_engines, precision_kwargs, timed_frames
from rp_plus.tracking import StreamTrackers


@dataclass
class QueuedFrame:
    """Reader가 큐에 넣는 프레임 한 장."""

    stream_id: str
    frame_idx: int
    media_ts: float
    image: np.ndarray
    decode_ms: float
    t_read: float


class _ReaderDone:
    """Reader 하나가 끝났다는 표시. 오류로 끝났으면 error에 그 예외가 들어 있어요."""

    def __init__(self, stream_id: str, error: BaseException | None = None):
        self.stream_id = stream_id
        self.error = error


class BatchBuilder:
    """큐에서 프레임을 꺼내 batch로 묶어요.

    규칙: 첫 프레임이 올 때까지는 기다리고, 그 뒤로는 batch_size가 차거나
    max_wait_ms가 지나면 지금까지 모인 것으로 내보내요. 느린 Stream 하나 때문에
    다른 프레임들이 마냥 기다리지 않게 하려는 거예요.
    """

    def __init__(self, frame_queue: queue.Queue, batch_size: int, max_wait_ms: float, n_readers: int,
                 clock=time.perf_counter):
        self._queue = frame_queue
        self._batch_size = batch_size
        self._max_wait = max_wait_ms / 1000.0
        self._readers_left = n_readers
        self._clock = clock

    def next_batch(self) -> list[QueuedFrame] | None:
        """다음 batch. 모든 Reader가 끝나고 큐도 비었으면 None."""
        batch: list[QueuedFrame] = []
        deadline = None
        while len(batch) < self._batch_size:
            if self._readers_left == 0 and self._queue.empty():
                break
            try:
                if deadline is None:
                    item = self._queue.get(timeout=0.5)        # 첫 프레임: 올 때까지 (짧게 끊어 가며) 기다림
                else:
                    remaining = deadline - self._clock()
                    if remaining <= 0:
                        break
                    item = self._queue.get(timeout=remaining)
            except queue.Empty:
                if deadline is None:
                    continue
                break
            if isinstance(item, _ReaderDone):
                self._readers_left -= 1
                if item.error is not None:
                    raise RuntimeError(f"{item.stream_id} 영상을 읽다가 오류가 났어요") from item.error
                continue
            batch.append(item)
            if deadline is None:
                deadline = self._clock() + self._max_wait
        return batch or None


def _reader(spec: StreamSpec, repo, exp: ExperimentConfig, frame_queue: queue.Queue,
            stop: threading.Event, clock) -> None:
    """Reader 스레드가 하는 일: 프레임을 읽어 큐에 넣고, 끝나면 끝났다는 표시를 넣어요."""
    error = None
    try:
        for frame_idx, ts, image, decode_ms, t_read in timed_frames(spec, repo, exp.analysis_fps, exp.measure_sec, clock):
            item = QueuedFrame(spec.id, frame_idx, ts, image, decode_ms, t_read)
            while not stop.is_set():
                try:
                    frame_queue.put(item, timeout=0.1)         # 큐가 가득 차면 자리가 날 때까지 기다림
                    break
                except queue.Full:
                    continue
            if stop.is_set():
                return
    except BaseException as exc:                               # 주 스레드에 알려야 조용히 멈추지 않아요
        error = exc
    finally:
        if not stop.is_set():
            frame_queue.put(_ReaderDone(spec.id, error))


def run_batched(exp: ExperimentConfig, specs: dict[str, StreamSpec], repo, params: dict | None = None,
                clock=time.perf_counter) -> RunResult:
    """Batched 파이프라인을 한 번 돌려요."""
    from ultralytics import YOLO

    repo = Path(repo)
    stream_ids = list(exp.streams)
    model = YOLO(exp.model)                                    # 모델 객체는 하나
    trackers = StreamTrackers(stream_ids, repo / exp.tracker, class_ids=list(exp.classes))
    engines = build_engines(exp, repo, params)

    result = RunResult(pipeline="batched", n_streams=len(stream_ids), analysis_fps=exp.analysis_fps,
                       event_logs={sid: EventLog() for sid in engines},
                       track_ids={sid: set() for sid in stream_ids})
    meter = ThroughputMeter(warmup_batches=exp.warmup_batches, clock=clock)
    last_ts: dict[str, float] = {}

    frame_queue: queue.Queue = queue.Queue(maxsize=exp.queue_maxsize)
    stop = threading.Event()
    readers = [threading.Thread(target=_reader, args=(specs[sid], repo, exp, frame_queue, stop, clock),
                                name=f"reader-{sid}", daemon=True) for sid in stream_ids]
    builder = BatchBuilder(frame_queue, exp.batch_size, exp.max_wait_ms, len(readers), clock)

    if exp.warmup_batches == 0:
        meter.start()
    for thread in readers:
        thread.start()
    try:
        while (batch := builder.next_batch()) is not None:
            t_dequeue = clock()
            measuring = not meter.in_warmup

            outputs = model.predict(
                [item.image for item in batch], classes=list(exp.classes), imgsz=exp.imgsz,
                conf=exp.conf, device=exp.device, verbose=False, **precision_kwargs(exp.half),
            )
            sync_gpu()
            t_infer_end = clock()

            # 결과를 Stream별로 나눠 넣어요. batch 안의 순서 = 큐에서 꺼낸 순서라서
            # 같은 Stream의 프레임이 두 장 들어 있어도 읽은 순서대로 처리돼요.
            for item, output in zip(batch, outputs):
                sid = item.stream_id
                dets = trackers.update(sid, output)
                result.track_ids[sid].update(d.track_id for d in dets)
                if sid in engines:
                    result.event_logs[sid].add(engines[sid].update(item.frame_idx, item.media_ts, dets))
                result.records.append(FrameRecord(
                    sid, item.frame_idx, item.media_ts, item.decode_ms, item.t_read,
                    t_dequeue=t_dequeue, t_infer_end=t_infer_end, t_event_end=clock(), measured=measuring,
                ))
                last_ts[sid] = item.media_ts
            meter.add_batch(len(batch))
    finally:
        stop.set()                                             # 오류가 나도 Reader가 큐에서 영원히 기다리지 않게
        meter.stop()
        for thread in readers:
            thread.join(timeout=5)

    for sid, engine in engines.items():
        if sid in last_ts:
            result.event_logs[sid].add(engine.finish(last_ts[sid]))
    result.frames = meter.frames
    result.wall_sec = meter.wall_sec or 0.0
    return result
