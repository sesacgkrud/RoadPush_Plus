"""영상 읽기(video.py)와 streams.yaml 읽기 테스트.

실제 거리 영상 없이, OpenCV로 만든 작은 가짜 영상(64x48, 30fps, 90프레임 = 3초)을 써요.
"""

import cv2
import numpy as np
import pytest

from rp_plus.config import load_streams
from rp_plus.video import analysis_fps_actual, compute_stride, iter_analysis_frames, media_ts, probe


@pytest.fixture(scope="module")
def video_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "fake.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    for i in range(90):
        writer.write(np.full((48, 64, 3), i * 2, dtype=np.uint8))
    writer.release()
    return path


# ---------- 영상 정보 ----------

def test_probe_reads_basic_info(video_path):
    info = probe(video_path)
    assert info.fps == pytest.approx(30.0)
    assert (info.width, info.height) == (64, 48)
    assert info.frame_count == 90
    assert info.duration_sec == pytest.approx(3.0)


def test_probe_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        probe(tmp_path / "nope.mp4")


# ---------- stride와 시각 ----------

@pytest.mark.parametrize("source_fps, expected", [(30, 3), (29.97, 3), (60, 6), (10, 1), (5, 1)])
def test_compute_stride(source_fps, expected):
    assert compute_stride(source_fps, analysis_fps=10) == expected


def test_actual_analysis_fps_is_recorded_not_assumed():
    # 25fps 영상은 딱 10 FPS로 나눌 수 없어요. 실제 분석 FPS를 계산해서 결과에 남겨요.
    stride = compute_stride(25, analysis_fps=10)
    assert analysis_fps_actual(25, stride) == pytest.approx(25 / stride)
    assert analysis_fps_actual(30, 3) == pytest.approx(10.0)


def test_media_ts_is_frame_index_over_source_fps():
    assert media_ts(0, 30) == 0.0
    assert media_ts(45, 30) == pytest.approx(1.5)


# ---------- 분석 프레임 읽기 ----------

def test_iter_analysis_frames_applies_stride(video_path):
    out = list(iter_analysis_frames(video_path, stride=3))
    assert [idx for idx, _ts, _frame in out] == list(range(0, 90, 3))
    assert out[1][1] == pytest.approx(0.1)
    assert out[-1][1] == pytest.approx(87 / 30)
    assert out[0][2].shape == (48, 64, 3)


def test_frames_are_the_right_ones(video_path):
    # 가짜 영상의 밝기는 프레임 번호 × 2. 건너뛴 뒤에도 맞는 프레임을 받는지 확인해요.
    for idx, _ts, frame in iter_analysis_frames(video_path, stride=30):
        assert abs(float(frame.mean()) - idx * 2) < 4


def test_iter_analysis_frames_respects_clip(video_path):
    # 1초~2초 구간: 프레임 30~59 중 3장에 1장 → 30, 33, ..., 57
    out = list(iter_analysis_frames(video_path, stride=3, clip=(1.0, 2.0)))
    assert [idx for idx, _ts, _frame in out] == list(range(30, 60, 3))
    assert out[0][1] == pytest.approx(1.0)


def test_clip_longer_than_video_stops_at_video_end(video_path):
    out = list(iter_analysis_frames(video_path, stride=3, clip=(2.0, 100.0)))
    assert [idx for idx, _ts, _frame in out] == list(range(60, 90, 3))


# ---------- 정해진 프레임만 꺼내기 ----------

def test_read_frames_at_returns_exactly_those_frames(video_path):
    from rp_plus.video import read_frames_at

    frames = read_frames_at(video_path, [45, 0, 89, 45])
    assert sorted(frames) == [0, 45, 89]
    for idx, frame in frames.items():
        assert abs(float(frame.mean()) - idx * 2) < 4      # 밝기 = 프레임 번호 × 2


def test_read_frames_at_skips_frames_beyond_video_end(video_path):
    from rp_plus.video import read_frames_at

    assert sorted(read_frames_at(video_path, [10, 500])) == [10]
    assert read_frames_at(video_path, []) == {}


# ---------- streams.yaml ----------

STREAMS_YAML = """
analysis_fps: 10
streams:
  - id: S01
    path: data/videos/S01.mp4
    source_fps: 30
    clip: [0, 180]
    split_at: 72
  - id: S02
    path: data/videos/S02.mp4
    source_fps: 25
    clip: [10, 190]
    split_at: 82
"""


def write(tmp_path, text):
    path = tmp_path / "streams.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_streams(tmp_path):
    cfg = load_streams(write(tmp_path, STREAMS_YAML))
    assert cfg.analysis_fps == 10
    assert list(cfg.streams) == ["S01", "S02"]
    s01 = cfg.streams["S01"]
    assert s01.path == "data/videos/S01.mp4"
    assert s01.clip == (0.0, 180.0)
    assert s01.split_at == 72.0


def test_split_of_tells_tune_from_eval(tmp_path):
    s01 = load_streams(write(tmp_path, STREAMS_YAML)).streams["S01"]
    assert s01.split_of(10.0) == "tune"
    assert s01.split_of(71.9) == "tune"
    assert s01.split_of(72.0) == "eval"      # split_at 시각부터 평가 구간
    assert s01.split_of(179.0) == "eval"
    assert s01.split_of(200.0) is None       # 사용 구간 밖


def test_split_at_outside_clip_raises(tmp_path):
    bad = STREAMS_YAML.replace("split_at: 72", "split_at: 500")
    with pytest.raises(ValueError, match="split_at"):
        load_streams(write(tmp_path, bad))


def test_duplicate_stream_id_raises(tmp_path):
    bad = STREAMS_YAML.replace("id: S02", "id: S01")
    with pytest.raises(ValueError, match="S01"):
        load_streams(write(tmp_path, bad))


def test_unknown_stream_is_reported_clearly(tmp_path):
    cfg = load_streams(write(tmp_path, STREAMS_YAML))
    with pytest.raises(KeyError, match="S09"):
        cfg.get("S09")
