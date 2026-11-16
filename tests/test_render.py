"""결과 영상 만들기 테스트 (M4-9). 가짜 추적 로그와 가짜 영상을 써요 (GPU 불필요)."""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from rp_plus.events import Detection
from rp_plus.eventlog import run_events
from rp_plus.render import EVENT_COLORS, active_events_at, render_frame, render_video
from test_eventlog import CAST, write_fake_inputs

REPO = Path(__file__).resolve().parents[1]


def event(type_, track_id, confirm_ts, end_ts=None):
    return {"type": type_, "track_id": track_id, "confirm_ts": confirm_ts, "end_ts": end_ts}


@pytest.fixture
def cfg():
    return yaml.safe_load((REPO / "configs" / "evidence.yaml").read_text(encoding="utf-8"))


# ---------- 어느 시각에 어떤 이벤트가 진행 중인가 ----------

def test_event_is_active_from_confirm_to_end():
    events = [event("E1", 7, confirm_ts=11.6, end_ts=14.0)]
    assert active_events_at(events, 11.5) == {}
    assert active_events_at(events, 11.6) == {7: "E1"}
    assert active_events_at(events, 14.0) == {7: "E1"}
    assert active_events_at(events, 14.1) == {}


def test_event_without_end_stays_active():
    assert active_events_at([event("E2", 3, confirm_ts=10.0)], 999.0) == {3: "E2"}


def test_linked_e1_is_shown_as_e1e2():
    events = [event("E2", 1, 10.0), event("E1", 2, 11.6, 14.0), event("E1E2", 2, 11.6)]
    assert active_events_at(events, 12.0) == {1: "E2", 2: "E1E2"}
    assert active_events_at(events, 15.0) == {1: "E2"}          # E1이 끝나면 연결 표시도 끝


# ---------- 한 장 그리기 ----------

def test_render_frame_colors_boxes_by_event(zone_map, cfg):
    frame = np.full((300, 400, 3), 90, dtype=np.uint8)
    dets = [Detection(1, "car", 0.9, (40, 20, 120, 80)), Detection(2, "person", 0.9, (300, 120, 330, 220)),
            Detection(3, "person", 0.9, (200, 20, 230, 90))]
    out = render_frame(frame, zone_map, dets, {1: "E2", 2: "E1"}, "TEST t=12.0s", cfg)
    assert out.shape == frame.shape and not np.array_equal(out, frame)
    assert out[50, 40].tolist() == list(EVENT_COLORS["E2"])     # 차량 박스의 왼쪽 변
    assert out[200, 300].tolist() == list(EVENT_COLORS["E1"])   # 사람 박스의 왼쪽 변
    assert (frame == 90).all()                                  # 원본은 그대로


# ---------- 영상으로 끝까지 ----------

@pytest.fixture
def rendered_inputs(tmp_path, zone_data, params):
    """가짜 추적 로그 → 이벤트 판정 → 프레임 번호가 맞는 가짜 영상(400x300, 390프레임)."""
    log_dir, zones_path, params_path = write_fake_inputs(tmp_path, zone_data, params, CAST)
    events_dir = tmp_path / "events"
    run_events("TEST", log_dir, zones_path, params_path, events_dir)
    video = tmp_path / "TEST.mp4"
    rng = np.random.default_rng(0)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (400, 300))
    for _ in range(390):
        writer.write(rng.integers(0, 256, size=(300, 400, 3), dtype=np.uint8))
    writer.release()
    return video, log_dir, zones_path, events_dir


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    info = (int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS),
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def test_render_video_writes_every_analysis_frame(tmp_path, rendered_inputs, cfg):
    video, log_dir, zones_path, events_dir = rendered_inputs
    out = tmp_path / "renders" / "TEST.mp4"
    meta = render_video("TEST", video, log_dir, zones_path, events_dir, out, cfg)
    assert meta["n_frames"] == meta["n_frames_expected"] == 130
    assert meta["fps"] == pytest.approx(10.0)                   # 분석 간격 0.1초 → 실제 시간과 같은 속도
    n, fps, width, height = video_info(out)
    assert (n, width, height) == (130, 400, 300) and fps == pytest.approx(10.0)


def test_render_video_clip(tmp_path, rendered_inputs, cfg):
    video, log_dir, zones_path, events_dir = rendered_inputs
    out = tmp_path / "clip.mp4"
    meta = render_video("TEST", video, log_dir, zones_path, events_dir, out, cfg, clip=(11.0, 12.0))
    assert meta["n_frames"] == 10
    assert meta["first_ts"] == pytest.approx(11.0) and meta["last_ts"] == pytest.approx(11.9)


def test_render_video_empty_clip_is_reported(tmp_path, rendered_inputs, cfg):
    video, log_dir, zones_path, events_dir = rendered_inputs
    with pytest.raises(ValueError, match="프레임"):
        render_video("TEST", video, log_dir, zones_path, events_dir, tmp_path / "x.mp4", cfg, clip=(500.0, 600.0))


def test_script_runs_from_command_line(tmp_path, rendered_inputs):
    video, log_dir, zones_path, events_dir = rendered_inputs
    out = tmp_path / "cli.mp4"
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "render_video.py"), "--stream", "TEST", "--video", str(video),
         "--tracklog-dir", str(log_dir), "--zones", str(zones_path), "--events-dir", str(events_dir),
         "--start", "10", "--end", "12", "--out", str(out)],
        capture_output=True, text=True, cwd=REPO)
    assert result.returncode == 0, result.stderr
    assert video_info(out)[0] == 20
    assert "눈으로 확인" in result.stdout
