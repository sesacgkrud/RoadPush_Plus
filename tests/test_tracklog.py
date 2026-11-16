"""추적 로그 읽기/쓰기 테스트 (형식: docs/02 4.2절)."""

import pytest

from rp_plus.events import Detection
from rp_plus.tracklog import iter_frames, read_frames, write_frames, write_tracklog


def row(frame_idx, media_ts, track_id, cls_id=0, cls_name="person", conf=0.9, box=(10, 20, 30, 40), stream_id="S01"):
    x1, y1, x2, y2 = box
    return {"stream_id": stream_id, "frame_idx": frame_idx, "media_ts": media_ts, "track_id": track_id,
            "cls_id": cls_id, "cls_name": cls_name, "conf": conf, "x1": x1, "y1": y1, "x2": x2, "y2": y2}


@pytest.fixture
def paths(tmp_path):
    return tmp_path / "S01.csv", tmp_path / "S01.frames.csv"


def test_frames_roundtrip(paths):
    _log, frames = paths
    write_frames(frames, [(0, 0.0), (3, 0.1), (6, 0.2)])
    assert read_frames(frames) == [(0, pytest.approx(0.0)), (3, pytest.approx(0.1)), (6, pytest.approx(0.2))]


def test_iter_frames_groups_detections_by_frame(paths):
    log, frames = paths
    write_frames(frames, [(0, 0.0), (3, 0.1)])
    write_tracklog(log, [
        row(0, 0.0, track_id=1),
        row(0, 0.0, track_id=2, cls_id=2, cls_name="car", conf=0.8, box=(100, 50, 200, 150)),
        row(3, 0.1, track_id=1),
    ])
    out = list(iter_frames(log, frames))
    assert [(f, pytest.approx(ts), len(dets)) for f, ts, dets in out] == [(0, 0.0, 2), (3, 0.1, 1)]
    car = out[0][2][1]
    assert car == Detection(track_id=2, cls_name="car", conf=pytest.approx(0.8), xyxy=(100.0, 50.0, 200.0, 150.0))


def test_frames_without_detections_are_still_yielded(paths):
    # 아무것도 안 잡힌 프레임도 "분석했다"는 사실이 필요해요 (안 보인 시간을 세야 하니까요).
    log, frames = paths
    write_frames(frames, [(0, 0.0), (3, 0.1), (6, 0.2)])
    write_tracklog(log, [row(0, 0.0, track_id=1), row(6, 0.2, track_id=1)])
    assert [len(dets) for _f, _ts, dets in iter_frames(log, frames)] == [1, 0, 1]


def test_empty_tracklog_is_fine(paths):
    log, frames = paths
    write_frames(frames, [(0, 0.0), (3, 0.1)])
    write_tracklog(log, [])
    assert [dets for _f, _ts, dets in iter_frames(log, frames)] == [[], []]


def test_detection_on_frame_missing_from_frames_file_raises(paths):
    log, frames = paths
    write_frames(frames, [(0, 0.0)])
    write_tracklog(log, [row(3, 0.1, track_id=1)])
    with pytest.raises(ValueError, match="frame_idx 3"):
        list(iter_frames(log, frames))


def test_frames_must_be_in_time_order(paths):
    log, frames = paths
    write_frames(frames, [(3, 0.1), (0, 0.0)])
    write_tracklog(log, [])
    with pytest.raises(ValueError, match="순서"):
        list(iter_frames(log, frames))


def test_stream_id_mismatch_raises(paths):
    log, frames = paths
    write_frames(frames, [(0, 0.0)])
    write_tracklog(log, [row(0, 0.0, track_id=1, stream_id="S02")])
    with pytest.raises(ValueError, match="S02"):
        list(iter_frames(log, frames, stream_id="S01"))


def test_missing_column_raises(paths):
    log, frames = paths
    write_frames(frames, [(0, 0.0)])
    log.write_text("stream_id,frame_idx,track_id\nS01,0,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="media_ts"):
        list(iter_frames(log, frames))
