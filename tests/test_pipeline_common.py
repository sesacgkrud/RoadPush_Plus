"""파이프라인 공용 부분과 실험 설정 읽기 테스트 (GPU 불필요)."""

import pytest

from rp_plus.config import load_experiment
from rp_plus.eventlog import EventLog
from rp_plus.pipeline.common import FrameRecord, RunResult

X1_YAML = """
run_id: X1
pipeline: batched
streams: [S01, S02, S03, S04]
analysis_fps: 10
measure_sec: 60
warmup_batches: 30
repeats: 3
model: yolo11n.pt
imgsz: 640
half: false
batch_size: 4
max_wait_ms: 20
queue_maxsize: 64
classes: [0, 1, 2, 3, 5, 7]
tracker: bytetrack
events_enabled: true
save_video: false
cooldown_sec: 60
engine: pytorch
"""


def write(tmp_path, text):
    path = tmp_path / "X1.yaml"
    path.write_text(text, encoding="utf-8")
    return path


# ---------- 실험 설정 ----------

def test_load_experiment_from_docs_example(tmp_path):
    exp = load_experiment(write(tmp_path, X1_YAML))
    assert exp.run_id == "X1" and exp.pipeline == "batched"
    assert exp.streams == ("S01", "S02", "S03", "S04")
    assert exp.classes == (0, 1, 2, 3, 5, 7)
    assert exp.batch_size == 4 and exp.half is False
    assert exp.tracker == "configs/trackers/bytetrack.yaml"      # 이름만 적으면 경로로 바꿔 줘요
    assert exp.conf == 0.1 and exp.power_mode is None             # 안 적은 값은 기본값


def test_missing_setting_is_reported(tmp_path):
    with pytest.raises(ValueError, match="warmup_batches"):
        load_experiment(write(tmp_path, X1_YAML.replace("warmup_batches: 30\n", "")))


def test_unknown_setting_is_reported(tmp_path):
    # 오타가 조용히 무시되면 "바꾼 줄 알았는데 안 바뀐" 실험이 돼요.
    with pytest.raises(ValueError, match="batchsize"):
        load_experiment(write(tmp_path, X1_YAML + "batchsize: 8\n"))


def test_unknown_pipeline_is_reported(tmp_path):
    with pytest.raises(ValueError, match="pipeline"):
        load_experiment(write(tmp_path, X1_YAML.replace("pipeline: batched", "pipeline: turbo")))


# ---------- 실행 결과 요약 ----------

def record(stream_id, t_read, wait_ms, infer_ms, event_ms, decode_ms=2.0, measured=True):
    t_dequeue = t_read + wait_ms / 1000
    t_infer_end = t_dequeue + infer_ms / 1000
    return FrameRecord(stream_id, frame_idx=0, media_ts=0.0, decode_ms=decode_ms, t_read=t_read,
                       t_dequeue=t_dequeue, t_infer_end=t_infer_end,
                       t_event_end=t_infer_end + event_ms / 1000, measured=measured)


def test_frame_record_latency_and_queue_wait():
    r = record("S01", t_read=10.0, wait_ms=5, infer_ms=20, event_ms=1)
    assert r.queue_wait_ms == pytest.approx(5.0)
    assert r.latency_ms == pytest.approx(26.0)       # 읽기 끝 → 이벤트 판정 끝


def test_summary_uses_docs_05_column_names():
    result = RunResult(pipeline="batched", n_streams=4, analysis_fps=10, frames=240, wall_sec=4.0)
    result.records = [record("S01", t_read=float(i), wait_ms=4, infer_ms=10, event_ms=1) for i in range(10)]
    s = result.summary()
    assert s["throughput_fps"] == pytest.approx(60.0)
    assert s["per_stream_fps"] == pytest.approx(15.0)
    assert s["rtf"] == pytest.approx(1.5)             # 60 ÷ (4 × 10)
    assert s["lat_p50_ms"] == pytest.approx(15.0)
    assert s["qwait_p95_ms"] == pytest.approx(4.0)
    assert s["decode_ms_mean"] == pytest.approx(2.0)


def test_summary_ignores_warmup_frames_in_timing_stats():
    result = RunResult(pipeline="baseline", n_streams=1, analysis_fps=10, frames=2, wall_sec=1.0)
    result.records = [
        record("S01", 0.0, wait_ms=0, infer_ms=500, event_ms=0, decode_ms=50, measured=False),   # 느린 첫 프레임
        record("S01", 1.0, wait_ms=0, infer_ms=10, event_ms=0),
        record("S01", 2.0, wait_ms=0, infer_ms=10, event_ms=0),
    ]
    s = result.summary()
    assert s["lat_p95_ms"] == pytest.approx(10.0)
    assert s["decode_ms_mean"] == pytest.approx(2.0)


def test_summary_of_empty_run_has_no_numbers():
    s = RunResult(pipeline="baseline", n_streams=2, analysis_fps=10).summary()
    assert s["throughput_fps"] is None and s["rtf"] is None and s["lat_p50_ms"] is None


def test_consistency_counts_ids_and_events():
    result = RunResult(pipeline="batched", n_streams=2, analysis_fps=10)
    result.track_ids = {"S01": {1, 2, 3}, "S02": {1}}
    log = EventLog()
    log.add([{"change": "confirmed", "event_id": "S01-E1-0001", "type": "E1"},
             {"change": "confirmed", "event_id": "S01-E2-0001", "type": "E2"},
             {"change": "ended", "event_id": "S01-E1-0001", "type": "E1"},
             {"change": "counted", "type": "C1", "line": "L1"}])
    result.event_logs = {"S01": log}
    assert result.consistency() == {
        "S01": {"n_track_ids": 3, "n_events": {"E1": 1, "E2": 1, "C1": 1}},
        "S02": {"n_track_ids": 1, "n_events": {}},
    }
