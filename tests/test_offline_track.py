"""추적 로그 만들기(offline_track.py) 테스트.

- boxes_to_rows: GPU 없이 돌아가요.
- gpu 표시가 붙은 테스트: 실제 YOLO11 + ByteTrack을 돌려요. 평소 `pytest`에서는 빠지고
  `pytest -m gpu`로 따로 실행해요 (가중치를 내려받고 GPU를 써서 느려요).
  거리 영상이 아직 없어서, Ultralytics에 들어 있는 샘플 사진(bus.jpg)을 반복한 가짜 영상을 써요.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from rp_plus.config import StreamSpec
from rp_plus.offline_track import boxes_to_rows

REPO = Path(__file__).resolve().parents[1]
NAMES = {0: "person", 2: "car", 5: "bus"}


def test_boxes_to_rows():
    rows = boxes_to_rows(
        "S01", frame_idx=30, ts=1.0,
        ids=np.array([7.0, 9.0]),
        xyxy=np.array([[10.0, 20.0, 30.0, 80.0], [100.0, 50.0, 300.0, 200.0]]),
        conf=np.array([0.91, 0.55]),
        cls=np.array([0.0, 5.0]),
        names=NAMES,
    )
    assert rows == [
        {"stream_id": "S01", "frame_idx": 30, "media_ts": 1.0, "track_id": 7, "cls_id": 0, "cls_name": "person",
         "conf": pytest.approx(0.91), "x1": 10.0, "y1": 20.0, "x2": 30.0, "y2": 80.0},
        {"stream_id": "S01", "frame_idx": 30, "media_ts": 1.0, "track_id": 9, "cls_id": 5, "cls_name": "bus",
         "conf": pytest.approx(0.55), "x1": 100.0, "y1": 50.0, "x2": 300.0, "y2": 200.0},
    ]
    assert isinstance(rows[0]["track_id"], int)


def test_boxes_to_rows_without_tracks_is_empty():
    assert boxes_to_rows("S01", 0, 0.0, None, np.empty((0, 4)), np.empty(0), np.empty(0), NAMES) == []


@pytest.mark.gpu
def test_run_tracklog_on_sample_image_video(tmp_path):
    import cv2
    import ultralytics
    import yaml

    from rp_plus.offline_track import run_tracklog
    from rp_plus.tracklog import iter_frames

    # bus.jpg(사람 여러 명 + 버스)를 60프레임 = 2초짜리 영상으로 만들어요.
    image = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    height, width = image.shape[:2]
    video = tmp_path / "videos" / "FAKE.mp4"
    video.parent.mkdir()
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (width, height))
    for _ in range(60):
        writer.write(image)
    writer.release()

    cfg = yaml.safe_load((REPO / "configs" / "tracklog.yaml").read_text(encoding="utf-8"))
    cfg["tracker"] = str(REPO / cfg["tracker"])
    spec = StreamSpec(id="FAKE", path=str(video), source_fps=30, clip=(0.0, 2.0), split_at=1.0)
    out_dir, frames_dir = tmp_path / "tracklogs", tmp_path / "frames"

    meta = run_tracklog(spec, analysis_fps=10, cfg=cfg, repo=tmp_path, out_dir=out_dir, frames_dir=frames_dir)

    assert meta["stride"] == 3 and meta["n_frames"] == 20
    assert meta["analysis_fps_actual"] == pytest.approx(10.0)
    assert (frames_dir / "FAKE.jpg").is_file()
    saved = json.loads((out_dir / "FAKE.meta.json").read_text(encoding="utf-8"))
    assert saved["env"]["gpu_name"] and saved["tracker_params"]["tracker_type"] == "bytetrack"

    # 만든 로그를 이벤트 엔진이 읽는 방식 그대로 다시 읽어 봐요.
    frames = list(iter_frames(out_dir / "FAKE.csv", out_dir / "FAKE.frames.csv", stream_id="FAKE"))
    assert len(frames) == 20
    last_dets = frames[-1][2]
    assert {"person", "bus"} <= {d.cls_name for d in last_dets}
    # 가만히 있는 장면이니, 같은 대상은 끝까지 같은 ID여야 해요.
    ids_first = {d.track_id for d in frames[5][2]}
    ids_last = {d.track_id for d in last_dets}
    assert ids_first == ids_last
    # 박스는 원본 해상도 좌표 안에 있어요.
    for d in last_dets:
        x1, y1, x2, y2 = d.xyxy
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
