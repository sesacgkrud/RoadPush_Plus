"""파이프라인을 실제 GPU에서 끝까지 돌려 보는 테스트 (`pytest -m gpu`).

가짜 영상 2개(conftest.py의 toy_repo)를 써요. "끝까지 돌고 기록이 말이 되는지"를 보는 동작 확인이고,
여기서 나오는 속도 숫자는 측정 조건을 고정한 실험이 아니라서 어디에도 보고하지 않아요.
"""

import pytest

from rp_plus.config import ExperimentConfig

pytestmark = pytest.mark.gpu


def make_exp(pipeline: str, **overrides) -> ExperimentConfig:
    values = dict(
        run_id="TOY", pipeline=pipeline, streams=("T01", "T02"), analysis_fps=10, measure_sec=4,
        warmup_batches=5, repeats=1, model="yolo11n.pt", imgsz=640, half=False, batch_size=2,
        classes=(0, 1, 2, 3, 5, 7), tracker="configs/trackers/bytetrack.yaml",
        events_enabled=True, cooldown_sec=0,
    )
    values.update(overrides)
    return ExperimentConfig(**values)


def check_run(result, n_streams=2, frames_per_stream=40, warmup=5):
    # 분석 프레임 40장 × 2 Stream 중 warm-up 5바퀴(10장)를 뺀 70장이 측정 구간이에요.
    assert len(result.records) == frames_per_stream * n_streams
    assert result.frames == (frames_per_stream - warmup) * n_streams
    assert sum(r.measured for r in result.records) == result.frames
    for r in result.records:
        assert r.t_read <= r.t_dequeue <= r.t_infer_end <= r.t_event_end
        assert r.decode_ms >= 0
    s = result.summary()
    assert s["throughput_fps"] > 0 and s["rtf"] > 0
    assert s["lat_p50_ms"] > 0 and s["lat_p95_ms"] >= s["lat_p50_ms"]
    assert s["decode_ms_mean"] > 0
    # 두 Stream 모두 대상이 추적됐고, 이벤트 엔진도 Stream마다 돌았어요.
    assert all(len(ids) > 0 for ids in result.track_ids.values())
    assert set(result.event_logs) == {"T01", "T02"}
    return s


def test_baseline_runs_to_the_end(toy_repo, params):
    from rp_plus.pipeline.baseline import run_baseline

    repo, specs = toy_repo
    result = run_baseline(make_exp("baseline"), specs, repo, params)
    assert result.pipeline == "baseline"
    s = check_run(result)
    assert s["qwait_p95_ms"] == 0.0          # Baseline에는 큐가 없어요


def test_baseline_without_events(toy_repo):
    from rp_plus.pipeline.baseline import run_baseline

    repo, specs = toy_repo
    result = run_baseline(make_exp("baseline", events_enabled=False), specs, repo)
    assert result.event_logs == {}
    assert result.frames == 70
