"""GPU 샘플러(bench/gpu_sampler.py) 테스트.

해석·요약은 GPU 없이 돌아가고, 실제 nvidia-smi를 부르는 테스트는 없으면 건너뛰어요.
"""

import shutil
import time

import pytest

from rp_plus.bench.gpu_sampler import (
    QUERY_FIELDS, GpuSampler, build_command, check_samples, parse_line, summarize,
)

needs_nvidia_smi = pytest.mark.skipif(shutil.which("nvidia-smi") is None, reason="nvidia-smi 없음")


def sample(util=50.0, mem=1000.0, clock=2000.0, temp=60.0, power=80.0):
    return {"timestamp": "2026/11/16 10:58:03.080", "utilization.gpu": util, "memory.used": mem,
            "clocks.sm": clock, "temperature.gpu": temp, "power.draw": power}


# ---------- 질의 문자열 (쉼표 확인) ----------

def test_query_matches_docs_03_exactly():
    # docs/03 2절의 질의. 쉼표가 하나라도 빠지면 값이 통째로 비어요 (수업 2-5의 실수).
    cmd = build_command(interval_ms=500, device=0)
    assert "--query-gpu=timestamp,utilization.gpu,memory.used,clocks.sm,temperature.gpu,power.draw" in cmd
    assert "--format=csv,noheader,nounits" in cmd
    assert cmd[cmd.index("-lms") + 1] == "500"


def test_query_has_one_comma_between_every_field():
    query = next(a for a in build_command(500, 0) if a.startswith("--query-gpu="))
    assert query.count(",") == len(QUERY_FIELDS) - 1


# ---------- 한 줄 해석 ----------

def test_parse_line():
    row = parse_line("2026/11/16 10:58:03.080, 37, 1024, 2100, 61, 78.52")
    assert row == {"timestamp": "2026/11/16 10:58:03.080", "utilization.gpu": 37.0, "memory.used": 1024.0,
                   "clocks.sm": 2100.0, "temperature.gpu": 61.0, "power.draw": 78.52}


def test_parse_line_keeps_na_as_none():
    row = parse_line("2026/11/16 10:58:03.080, 37, 1024, [N/A], 61, [N/A]")
    assert row["clocks.sm"] is None and row["power.draw"] is None
    assert row["utilization.gpu"] == 37.0


@pytest.mark.parametrize("line", ["", "   ", "garbage", "a, b, c"])
def test_parse_line_ignores_broken_lines(line):
    assert parse_line(line) is None


# ---------- 요약 ----------

def test_summarize_uses_result_csv_column_names():
    s = summarize([sample(util=40, mem=900, clock=2000, temp=55, power=70),
                   sample(util=60, mem=1500, clock=1900, temp=65, power=90)])
    assert s["gpu_util_mean"] == pytest.approx(50.0)
    assert s["gpu_util_max"] == 60.0
    assert s["vram_peak_mb"] == 1500.0
    assert s["sm_clock_mean"] == pytest.approx(1950.0)
    assert s["sm_clock_min"] == 1900.0
    assert s["temp_max"] == 65.0
    assert s["power_mean"] == pytest.approx(80.0)
    assert s["n_samples"] == 2


def test_clock_drop_over_15_percent_is_flagged():
    # 처음 2000MHz → 최저 1600MHz: 20% 하락 → 온도 제한 의심 (docs/05 3절)
    s = summarize([sample(clock=2000), sample(clock=1900), sample(clock=1600)])
    assert s["sm_clock_drop_pct"] == pytest.approx(20.0)
    assert s["throttle_suspected"] is True


def test_small_clock_drop_is_not_flagged():
    s = summarize([sample(clock=2000), sample(clock=1800)])
    assert s["sm_clock_drop_pct"] == pytest.approx(10.0)
    assert s["throttle_suspected"] is False


def test_summarize_skips_missing_values():
    s = summarize([sample(power=None), sample(power=80.0)])
    assert s["power_mean"] == pytest.approx(80.0)
    all_missing = summarize([sample(clock=None), sample(clock=None)])
    assert all_missing["sm_clock_mean"] is None
    assert all_missing["throttle_suspected"] is None


# ---------- 수집값이 비었는지 검사 ----------

def test_check_samples_passes_on_good_data():
    check_samples([sample(), sample()])


def test_check_samples_raises_when_nothing_collected():
    with pytest.raises(RuntimeError, match="한 건도"):
        check_samples([])


def test_check_samples_raises_when_a_field_is_always_empty():
    with pytest.raises(RuntimeError, match="utilization.gpu"):
        check_samples([sample(util=None), sample(util=None)])


# ---------- 실제 nvidia-smi ----------

@needs_nvidia_smi
def test_real_sampler_collects_samples():
    with GpuSampler(interval_ms=200) as sampler:
        time.sleep(1.5)
    samples = sampler.samples
    assert len(samples) >= 3
    check_samples(samples)
    assert summarize(samples)["vram_peak_mb"] is not None


@needs_nvidia_smi
def test_real_sampler_stops_cleanly():
    sampler = GpuSampler(interval_ms=200)
    sampler.start()
    time.sleep(0.6)
    sampler.stop()
    n = len(sampler.samples)
    time.sleep(0.5)
    assert len(sampler.samples) == n          # 멈춘 뒤에는 더 쌓이지 않아요
    assert not sampler.running
