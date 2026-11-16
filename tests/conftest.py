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
