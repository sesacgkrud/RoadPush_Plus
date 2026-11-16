"""테스트 공통 준비물.

docs/04 10절의 "가짜 구역"을 여기서 만들어요. 화면은 400x300 이라고 가정해요.

    y=0   ┌──────────────────────────────┐
          │        보도 (sidewalk)        │
    y=100 ├─────────┬────────┬───────────┤
          │         │횡단보도 │           │
          │  차도   │(cross- │   차도    │
          │ (road)  │ walk)  │  (road)   │
    y=300 └─────────┴────────┴───────────┘
         x=0      x=150    x=250       x=400

차도 다각형은 아래쪽 전체이고, 횡단보도는 그 위에 겹쳐 그려요.
겹친 곳은 우선순위(crosswalk > sidewalk > road)로 횡단보도가 돼요.
"""

import copy
import json

import pytest

from rp_plus.zones import ZoneMap

FAKE_ZONES = {
    "stream_id": "TEST",
    "image_size": [400, 300],
    "zones": [
        {"name": "sidewalk_top", "type": "sidewalk",
         "polygon": [[0, 0], [400, 0], [400, 100], [0, 100]]},
        {"name": "road_bottom", "type": "road",
         "polygon": [[0, 100], [400, 100], [400, 300], [0, 300]]},
        {"name": "crosswalk_mid", "type": "crosswalk",
         "polygon": [[150, 100], [250, 100], [250, 300], [150, 300]]},
    ],
    "lines": [
        # 보도를 세로로 가로지르는 기준선. 선의 동쪽(오른쪽)이 +1.
        {"name": "L1", "p1": [200, 0], "p2": [200, 100], "positive": "east"},
    ],
    "notes": "테스트용 가짜 구역",
}


# 테스트의 기대값(예: "진입 + 0.6초에 확정")은 docs/04 3절의 초안 값을 기준으로 해요.
# configs/events.yaml 을 나중에 조정해도 테스트가 흔들리지 않게 여기에 따로 고정해 둬요.
TEST_PARAMS = {
    "margin_px": 8,
    "min_conf": 0.35,
    "min_track_age_sec": 0.5,
    "lost_sec": 1.0,
    "e1_confirm_sec": 0.6,
    "e1_end_sec": 0.6,
    "e1_cooldown_sec": 3.0,
    "e2_dwell_sec": 10.0,
    "e2_end_gap_sec": 2.0,
    "e2_still_px": None,
    "link_max_dist_px": None,
    "c1_margin_px": 8,
    "c1_reverse_ignore_sec": 2.0,
    "e3_min_dist_px": 80,
}


@pytest.fixture
def params():
    return dict(TEST_PARAMS)


@pytest.fixture
def zone_data():
    """고쳐 써도 다른 테스트에 영향이 없는 구역 dict 사본."""
    return copy.deepcopy(FAKE_ZONES)


@pytest.fixture
def zone_map(zone_data):
    return ZoneMap.from_dict(zone_data)


@pytest.fixture
def engine(zone_map, params):
    from rp_plus.events import EventEngine

    return EventEngine("TEST", zone_map, params)


@pytest.fixture
def zone_file(tmp_path, zone_data):
    path = tmp_path / "TEST.json"
    path.write_text(json.dumps(zone_data), encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def toy_repo(tmp_path_factory):
    """파이프라인 GPU 테스트용 작은 "저장소": 가짜 영상 2개 + 구역 파일 + 추적기 설정.

    거리 영상이 아직 없어서, Ultralytics 샘플 사진(bus.jpg)에서 창을 조금씩 옮겨 가며 잘라
    대상이 움직이는 4초짜리 영상(600x900, 30fps, 120프레임 → 분석 프레임 40장)을 만들어요.
    (repo 경로, {stream_id: StreamSpec})을 돌려줘요.
    """
    import shutil
    from pathlib import Path

    import cv2
    import numpy as np
    import ultralytics

    from rp_plus.config import StreamSpec

    real_repo = Path(__file__).resolve().parents[1]
    repo = tmp_path_factory.mktemp("toy_repo")
    image = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    width, height, n = 600, 900, 120
    plans = {
        "T01": (60, np.linspace(0, 200, n).astype(int)),      # 오른쪽으로 움직이는 창
        "T02": (120, np.linspace(200, 0, n).astype(int)),     # 왼쪽으로 움직이는 창
    }
    (repo / "data" / "videos").mkdir(parents=True)
    (repo / "configs" / "zones").mkdir(parents=True)
    (repo / "configs" / "trackers").mkdir(parents=True)
    shutil.copy(real_repo / "configs" / "trackers" / "bytetrack.yaml", repo / "configs" / "trackers")

    specs = {}
    for sid, (top, xs) in plans.items():
        path = repo / "data" / "videos" / f"{sid}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (width, height))
        for x in xs:
            writer.write(image[top:top + height, x:x + width])
        writer.release()
        specs[sid] = StreamSpec(id=sid, path=f"data/videos/{sid}.mp4", source_fps=30, clip=(0.0, 4.0), split_at=2.0)
        zones = {
            "stream_id": sid, "image_size": [width, height],
            "zones": [
                {"name": "road", "type": "road", "polygon": [[0, 300], [width, 300], [width, 650], [0, 650]]},
                {"name": "sidewalk", "type": "sidewalk", "polygon": [[0, 650], [width, 650], [width, height], [0, height]]},
            ],
            "lines": [{"name": "L1", "p1": [300, 650], "p2": [300, height], "positive": "east"}],
        }
        (repo / "configs" / "zones" / f"{sid}.json").write_text(json.dumps(zones), encoding="utf-8")
    return repo, specs
