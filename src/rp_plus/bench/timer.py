"""시간 재기와 통계 (docs/05_실험계획.md 2·3절).

- 처리량(FPS)은 warm-up을 뺀 구간에서만 재요.
- GPU 작업은 "시켜 놓고 바로 돌아오는" 방식이라, 시각을 찍기 전에 sync_gpu()로
  GPU가 일을 다 끝낼 때까지 기다려야 실제 걸린 시간이 나와요.
- 지연은 P50/P95, 반복 사이의 흔들림은 CV로 봐요.

sync_gpu()만 torch를 쓰고, 나머지는 GPU 없이 돌아가요.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import numpy as np


def sync_gpu() -> None:
    """GPU에 밀려 있는 작업이 끝날 때까지 기다려요. 구간 끝에서 시각을 찍기 직전에 불러요.

    CUDA를 쓸 수 없는 환경(GPU 없는 개발 중)에서는 아무것도 하지 않아요.
    """
    import torch   # 이벤트 엔진만 쓸 때는 torch가 필요 없도록 여기서 불러와요

    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ---------- 통계 ----------

def latency_summary(values_ms: Sequence[float]) -> dict:
    """지연 시간(ms) 목록의 요약: 개수, P50, P95, 평균, 최대.

    P95 = "100번 중 95번은 이 값보다 빨랐다". 평균만 보면 가끔 크게 늦는 프레임이 가려져요.
    """
    if len(values_ms) == 0:
        return {"n": 0, "p50_ms": None, "p95_ms": None, "mean_ms": None, "max_ms": None}
    arr = np.asarray(values_ms, dtype=float)
    return {
        "n": int(arr.size),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(arr.mean()),
        "max_ms": float(arr.max()),
    }


def cv(values: Sequence[float]) -> float | None:
    """변동계수 = 표준편차 ÷ 평균. 반복 측정이 얼마나 흔들렸는지 보는 값이에요 (0.05 = 5%).

    반복이 3회뿐인 작은 표본이라 표본 표준편차(n-1로 나눔)를 써요.
    값이 2개 미만이면 흔들림을 말할 수 없어서 None이에요.
    """
    if len(values) < 2:
        return None
    arr = np.asarray(values, dtype=float)
    return float(arr.std(ddof=1) / arr.mean())


def median(values: Sequence[float]) -> float:
    """중앙값. 결과표에는 3회 반복의 중앙값을 써요."""
    return float(np.median(np.asarray(values, dtype=float)))


def rtf(throughput_fps: float, n_streams: int, analysis_fps: float) -> float:
    """처리 속도 배율 = 처리량 ÷ (Stream 수 × 분석 FPS). 1 이상이면 실시간 처리 가능."""
    return throughput_fps / (n_streams * analysis_fps)


# ---------- 처리량 측정 ----------

class ThroughputMeter:
    """warm-up batch를 뺀 구간의 처리량(FPS)을 재요.

    쓰는 법 (batch 하나를 끝낼 때마다 add_batch):

        meter = ThroughputMeter(warmup_batches=30)
        for batch in batches:
            ...추론, 추적, 이벤트...
            sync_gpu()
            meter.add_batch(len(batch))
        meter.stop()
        print(meter.fps)

    시계는 warm-up의 마지막 batch가 끝난 순간부터 돌아요.
    warm-up이 0이면 start()를 직접 불러 시작 시각을 정해요.
    """

    def __init__(self, warmup_batches: int = 0, clock: Callable[[], float] = time.perf_counter):
        self.warmup_batches = warmup_batches
        self._clock = clock
        self._seen_batches = 0
        self._t_start: float | None = None
        self._t_stop: float | None = None
        self.frames = 0       # 측정 구간에서 처리한 프레임 수
        self.batches = 0      # 측정 구간의 batch 수

    def start(self) -> None:
        """측정 시작 시각을 지금으로 정해요 (warm-up이 없을 때)."""
        self._t_start = self._clock()

    def add_batch(self, n_frames: int) -> None:
        """batch 하나가 끝났음을 알려요. GPU를 썼다면 이 직전에 sync_gpu()를 불러요."""
        self._seen_batches += 1
        if self._seen_batches <= self.warmup_batches:
            if self._seen_batches == self.warmup_batches:
                self._t_start = self._clock()      # warm-up 끝 = 측정 시작
            return
        if self._t_start is None:
            raise RuntimeError("warm-up이 0이면 첫 batch 전에 start()를 불러야 해요")
        self.frames += n_frames
        self.batches += 1

    def stop(self) -> None:
        """측정을 끝내요. 이 뒤에 흐른 시간은 세지 않아요."""
        self._t_stop = self._clock()

    @property
    def in_warmup(self) -> bool:
        """아직 warm-up batch를 다 채우지 못했는지."""
        return self._seen_batches < self.warmup_batches

    @property
    def wall_sec(self) -> float | None:
        """측정 구간의 길이(초). 아직 시작 전이면 None."""
        if self._t_start is None:
            return None
        end = self._t_stop if self._t_stop is not None else self._clock()
        return end - self._t_start

    @property
    def fps(self) -> float | None:
        """측정 구간의 처리량. 잰 프레임이 없으면 None."""
        if self.frames == 0 or not self.wall_sec:
            return None
        return self.frames / self.wall_sec
