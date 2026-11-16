"""Stream별 추적기(tracking.py) 테스트 (M3-4, DECISIONS D-007 1안).

- 앞쪽 테스트는 가짜 탐지 결과를 넣어요. Ultralytics를 import하지만 GPU는 쓰지 않아요.
- gpu 표시 테스트는 실제 YOLO11로 "Stream별 model.track"(Baseline 방식)과
  "predict 한 번 + StreamTrackers"(Batched 방식)가 같은 ID를 내는지 확인해요 (`pytest -m gpu`).
  Ultralytics 내부 API를 쓰는 부분이라, 버전을 올렸을 때 이 테스트가 깨지면 바로 알 수 있어요.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rp_plus.tracking import StreamTrackers

REPO = Path(__file__).resolve().parents[1]
TRACKER_CFG = REPO / "configs" / "trackers" / "bytetrack.yaml"
NAMES = {0: "person", 2: "car", 4: "airplane"}
SHAPE = (300, 400)      # (높이, 너비)


def fake_result(boxes):
    """탐지 목록 [(x1, y1, x2, y2, conf, cls), ...] 으로 Ultralytics Results 흉내를 만들어요."""
    from ultralytics.engine.results import Boxes

    data = np.asarray(boxes, dtype=np.float32).reshape(-1, 6)
    return SimpleNamespace(boxes=Boxes(data, SHAPE), orig_img=np.zeros((*SHAPE, 3), dtype=np.uint8),
                           orig_shape=SHAPE, names=NAMES)


def test_same_object_keeps_its_id_across_frames():
    trackers = StreamTrackers(["S01"], TRACKER_CFG)
    ids = []
    for step in range(5):
        x = 100 + step * 4                                   # 조금씩 오른쪽으로 이동
        dets = trackers.update("S01", fake_result([(x, 100, x + 40, 200, 0.9, 0)]))
        assert len(dets) == 1
        ids.append(dets[0].track_id)
    assert len(set(ids)) == 1


def test_detection_fields_are_filled():
    trackers = StreamTrackers(["S01"], TRACKER_CFG)
    det = trackers.update("S01", fake_result([(100, 100, 140, 200, 0.9, 2)]))[0]
    assert det.cls_name == "car"
    assert det.conf == pytest.approx(0.9)
    assert det.xyxy == pytest.approx((100, 100, 140, 200), abs=1.0)
    assert isinstance(det.track_id, int)


def test_streams_do_not_share_tracker_state():
    # 두 Stream의 같은 자리에 대상이 있어도 서로의 ID에 영향을 주지 않아요.
    trackers = StreamTrackers(["S01", "S02"], TRACKER_CFG)
    box = [(100, 100, 140, 200, 0.9, 0)]
    first_s01 = trackers.update("S01", fake_result(box))[0].track_id
    for _ in range(3):                                       # S02에만 새 대상이 계속 생김
        trackers.update("S02", fake_result(box + [(300, 100, 340, 200, 0.9, 0)]))
    again_s01 = trackers.update("S01", fake_result(box))[0].track_id
    assert again_s01 == first_s01
    # ID는 추적기마다 따로 매겨져요: 두 Stream 모두 1번부터 시작.
    assert trackers.update("S02", fake_result(box))[0].track_id == first_s01


def test_class_filter_drops_unwanted_classes():
    # 수업 3-4에서 airplane 같은 엉뚱한 클래스가 섞였던 교훈: 추적기에 넣기 전에 걸러요.
    trackers = StreamTrackers(["S01"], TRACKER_CFG, class_ids=[0, 2])
    dets = trackers.update("S01", fake_result([(100, 100, 140, 200, 0.9, 0), (200, 50, 300, 120, 0.9, 4)]))
    assert [d.cls_name for d in dets] == ["person"]


def test_boxes_are_clipped_to_image():
    # 화면 밖으로 나가는 대상: 추적기의 예측 박스가 화면을 넘어가도 화면 안으로 잘라요
    # (model.track도 그렇게 해요. 맞춰야 두 경로의 좌표가 같아요).
    trackers = StreamTrackers(["S01"], TRACKER_CFG)
    seen = 0
    for step in range(8):
        x = 330 + step * 5                                   # 너비 60짜리 박스가 오른쪽 끝(400)을 넘어가요
        for det in trackers.update("S01", fake_result([(x, 100, x + 60, 200, 0.9, 0)])):
            x1, y1, x2, y2 = det.xyxy
            assert 0 <= x1 <= x2 <= 400 and 0 <= y1 <= y2 <= 300
            seen += 1
    assert seen == 8


def test_no_detections_gives_empty_list():
    trackers = StreamTrackers(["S01"], TRACKER_CFG)
    assert trackers.update("S01", fake_result([])) == []


def test_unknown_stream_raises():
    trackers = StreamTrackers(["S01"], TRACKER_CFG)
    with pytest.raises(KeyError, match="S09"):
        trackers.update("S09", fake_result([]))


def test_reset_starts_ids_over():
    trackers = StreamTrackers(["S01"], TRACKER_CFG)
    box = [(100, 100, 140, 200, 0.9, 0)]
    first = trackers.update("S01", fake_result(box))[0].track_id
    trackers.update("S01", fake_result(box + [(300, 100, 340, 200, 0.9, 0)]))
    trackers.reset()
    assert trackers.update("S01", fake_result(box))[0].track_id == first


@pytest.mark.gpu
def test_batched_path_matches_per_stream_model_track():
    import cv2
    import ultralytics
    import yaml
    from ultralytics import YOLO

    # 샘플 사진에서 창을 조금씩 옮겨 가며 잘라, 대상이 움직이는 가짜 영상 2개를 만들어요.
    image = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    n, w, h = 40, 600, 900
    streams = {
        "S01": [image[60:60 + h, x:x + w].copy() for x in np.linspace(0, 200, n).astype(int)],
        "S02": [image[120:120 + h, x:x + w].copy() for x in np.linspace(200, 0, n).astype(int)],
    }
    cfg = yaml.safe_load((REPO / "configs" / "tracklog.yaml").read_text(encoding="utf-8"))
    kw = dict(classes=cfg["classes"], imgsz=cfg["imgsz"], conf=cfg["conf"], device=cfg["device"], verbose=False)

    # Baseline 방식: Stream마다 YOLO 객체를 따로 만들어 model.track
    baseline = {}
    for sid, frames in streams.items():
        model = YOLO(cfg["model"])
        per_frame = []
        for frame in frames:
            b = model.track(frame, persist=True, tracker=str(TRACKER_CFG), **kw)[0].boxes
            ids = [] if b.id is None else b.id.cpu().numpy().astype(int).tolist()
            boxes = np.empty((0, 4)) if b.id is None else b.xyxy.cpu().numpy()
            per_frame.append(dict(zip(ids, boxes)))
        baseline[sid] = per_frame

    # Batched 방식: YOLO 객체 하나, predict 한 번(batch 2), Stream별 추적기
    model = YOLO(cfg["model"])
    trackers = StreamTrackers(list(streams), TRACKER_CFG, class_ids=cfg["classes"])
    for i in range(n):
        results = model.predict([streams[sid][i] for sid in streams], **kw)
        for sid, result in zip(streams, results):
            dets = trackers.update(sid, result)
            expected = baseline[sid][i]
            assert {d.track_id for d in dets} == set(expected), f"{sid} frame {i}: ID가 달라요"
            for d in dets:
                # batch로 묶으면 탐지 좌표가 아주 조금(1~2px) 달라질 수 있어요.
                assert np.abs(np.asarray(d.xyxy) - expected[d.track_id]).max() < 3.0
