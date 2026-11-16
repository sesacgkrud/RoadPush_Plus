"""증거 이미지와 흐림 처리 테스트 (M2-7, docs/04 9절). 가짜 구역 그림은 conftest.py 참고."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from rp_plus.events import Detection
from rp_plus.evidence import blur_detections, evidence_path, render_evidence

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg():
    return yaml.safe_load((REPO / "configs" / "evidence.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def noisy():
    """알아볼 수 있는 무늬 대신 쓰는 잡음 이미지. 흐려지면 잡음(표준편차)이 크게 줄어요."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(300, 400, 3), dtype=np.uint8)


def sharpness(image, x1, y1, x2, y2) -> float:
    return float(image[y1:y2, x1:x2].std())


PERSON = Detection(track_id=1, cls_name="person", conf=0.9, xyxy=(100, 100, 160, 260))   # 60 x 160
CAR = Detection(track_id=2, cls_name="car", conf=0.9, xyxy=(200, 100, 360, 200))         # 160 x 100


# ---------- 흐림 처리 ----------

def test_person_top_quarter_is_blurred(noisy, cfg):
    out = blur_detections(noisy, [PERSON], cfg)
    # 위 1/4 (y 100~140)은 흐려지고, 그 아래 몸통은 그대로예요.
    assert sharpness(out, 100, 100, 160, 140) < sharpness(noisy, 100, 100, 160, 140) * 0.3
    assert np.array_equal(out[140:260, 100:160], noisy[140:260, 100:160])


def test_vehicle_bottom_part_is_blurred(noisy, cfg):
    out = blur_detections(noisy, [CAR], cfg)
    # 아래 40% (y 160~200)는 흐려지고, 위쪽은 그대로예요.
    assert sharpness(out, 200, 160, 360, 200) < sharpness(noisy, 200, 160, 360, 200) * 0.3
    assert np.array_equal(out[100:160, 200:360], noisy[100:160, 200:360])


def test_outside_boxes_is_untouched_and_original_is_kept(noisy, cfg):
    before = noisy.copy()
    out = blur_detections(noisy, [PERSON, CAR], cfg)
    assert np.array_equal(noisy, before)                 # 원본은 바꾸지 않아요
    assert np.array_equal(out[:100], noisy[:100])        # 박스 위쪽 전체
    assert np.array_equal(out[262:], noisy[262:])        # 박스 아래쪽 전체


def test_low_confidence_detections_are_blurred_too(noisy, cfg):
    # 개인정보는 넉넉하게: 이벤트 판정에 안 쓰는 낮은 신뢰도 탐지도 흐려요.
    faint = Detection(track_id=3, cls_name="person", conf=0.05, xyxy=PERSON.xyxy)
    out = blur_detections(noisy, [faint], cfg)
    assert sharpness(out, 100, 100, 160, 140) < sharpness(noisy, 100, 100, 160, 140) * 0.3


def test_tiny_far_away_person_is_still_blurred(noisy, cfg):
    tiny = Detection(track_id=4, cls_name="person", conf=0.9, xyxy=(300, 20, 310, 52))    # 10 x 32
    out = blur_detections(noisy, [tiny], cfg)
    assert sharpness(out, 300, 20, 310, 28) < sharpness(noisy, 300, 20, 310, 28) * 0.5


def test_box_partly_outside_image_does_not_crash(noisy, cfg):
    edge = Detection(track_id=5, cls_name="person", conf=0.9, xyxy=(-20, -30, 40, 120))
    gone = Detection(track_id=6, cls_name="car", conf=0.9, xyxy=(500, 400, 600, 500))
    out = blur_detections(noisy, [edge, gone], cfg)
    assert out.shape == noisy.shape
    assert sharpness(out, 0, 0, 40, 8) < sharpness(noisy, 0, 0, 40, 8) * 0.5


def test_other_classes_are_not_blurred(noisy, cfg):
    dog = Detection(track_id=7, cls_name="dog", conf=0.9, xyxy=PERSON.xyxy)
    assert np.array_equal(blur_detections(noisy, [dog], cfg), noisy)


# ---------- 증거 이미지 ----------

EVENT = {"event_id": "TEST-E1-0001", "stream_id": "TEST", "type": "E1", "track_id": 1,
         "confirm_ts": 11.6, "confirm_frame_idx": 348}


def test_render_evidence_blurs_then_draws(noisy, zone_map, cfg):
    out = render_evidence(noisy, zone_map, [PERSON, CAR], EVENT, cfg)
    assert out.shape == noisy.shape
    assert not np.array_equal(out, noisy)
    # 대상(track 1)의 박스 테두리는 빨간색으로 그려져요.
    assert out[200, 100].tolist() == [0, 0, 255]
    # 얼굴 부근은 그림을 덧그린 뒤에도 흐린 상태예요.
    assert sharpness(out, 110, 110, 150, 135) < sharpness(noisy, 110, 110, 150, 135) * 0.5


def test_evidence_file_name_starts_with_blur(tmp_path):
    # .gitignore가 results/evidence/ 에서 blur_ 로 시작하는 파일만 허용해요.
    path = evidence_path(tmp_path, EVENT)
    assert path.name == "blur_TEST-E1-0001.jpg"
    assert path.parent == tmp_path
