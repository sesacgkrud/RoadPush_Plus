"""측정 도구(bench/timer.py) 테스트. GPU 없이 돌아가요."""

import pytest

from rp_plus.bench.timer import ThroughputMeter, cv, latency_summary, median, rtf


class FakeClock:
    """테스트에서 시간을 마음대로 흘려보내는 시계."""

    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def advance(self, sec):
        self.t += sec


# ---------- 통계 ----------

def test_latency_summary_percentiles():
    s = latency_summary(list(range(1, 101)))      # 1, 2, ..., 100 ms
    assert s["n"] == 100
    assert s["p50_ms"] == pytest.approx(50.5)
    assert s["p95_ms"] == pytest.approx(95.05)
    assert s["mean_ms"] == pytest.approx(50.5)
    assert s["max_ms"] == 100


def test_latency_summary_of_nothing_is_empty():
    assert latency_summary([]) == {"n": 0, "p50_ms": None, "p95_ms": None, "mean_ms": None, "max_ms": None}


def test_cv_is_sample_std_over_mean():
    # 평균 100, 표본 표준편차 10 → CV 0.1 (10%)
    assert cv([90, 100, 110]) == pytest.approx(0.1)


def test_cv_of_identical_values_is_zero():
    assert cv([79.0, 79.0, 79.0]) == 0.0


def test_cv_needs_at_least_two_values():
    assert cv([79.0]) is None
    assert cv([]) is None


def test_median():
    assert median([3, 1, 2]) == 2
    assert median([4, 1, 3, 2]) == pytest.approx(2.5)


def test_rtf():
    # 4 Stream × 10 FPS = 40 FPS가 필요한데 60 FPS를 처리 → 1.5배
    assert rtf(60.0, n_streams=4, analysis_fps=10) == pytest.approx(1.5)


# ---------- 처리량 측정 (warm-up 제외) ----------

def test_throughput_excludes_warmup_batches():
    clock = FakeClock()
    meter = ThroughputMeter(warmup_batches=2, clock=clock)
    # warm-up 2 batch: 느려도 측정에 들어가지 않아요.
    for _ in range(2):
        clock.advance(5.0)
        meter.add_batch(4)
    # 측정 10 batch: batch마다 0.1초, 4장
    for _ in range(10):
        clock.advance(0.1)
        meter.add_batch(4)
    meter.stop()
    assert meter.frames == 40
    assert meter.wall_sec == pytest.approx(1.0)
    assert meter.fps == pytest.approx(40.0)
    assert meter.batches == 10


def test_throughput_without_warmup_starts_at_start():
    clock = FakeClock()
    meter = ThroughputMeter(warmup_batches=0, clock=clock)
    meter.start()
    clock.advance(2.0)
    meter.add_batch(8)
    meter.stop()
    assert meter.frames == 8
    assert meter.fps == pytest.approx(4.0)


def test_time_after_stop_is_not_counted():
    clock = FakeClock()
    meter = ThroughputMeter(warmup_batches=0, clock=clock)
    meter.start()
    clock.advance(1.0)
    meter.add_batch(10)
    meter.stop()
    clock.advance(100.0)
    assert meter.wall_sec == pytest.approx(1.0)


def test_only_warmup_means_nothing_measured():
    clock = FakeClock()
    meter = ThroughputMeter(warmup_batches=30, clock=clock)
    for _ in range(5):
        clock.advance(0.1)
        meter.add_batch(4)
    meter.stop()
    assert meter.frames == 0
    assert meter.fps is None
    assert meter.in_warmup
