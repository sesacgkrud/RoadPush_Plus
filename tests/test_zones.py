"""구역 판정(zones.py) 테스트. 가짜 구역 그림은 conftest.py 참고."""

import pytest

from rp_plus.zones import ZoneMap, foot_point

MARGIN = 8


# ---------- 발 위치 ----------

def test_foot_point_is_bottom_center_of_box():
    assert foot_point((100, 50, 140, 150)) == (120.0, 150.0)


# ---------- 구역 판정: classify ----------

def test_deep_inside_sidewalk(zone_map):
    assert zone_map.classify((50, 50), MARGIN) == ("sidewalk", "sidewalk_top")


def test_deep_inside_road(zone_map):
    assert zone_map.classify((50, 200), MARGIN) == ("road", "road_bottom")


def test_overlap_prefers_crosswalk_over_road(zone_map):
    # (200, 200)은 차도 다각형과 횡단보도 다각형 둘 다의 안쪽.
    assert zone_map.classify((200, 200), MARGIN) == ("crosswalk", "crosswalk_mid")


@pytest.mark.parametrize("y", [95, 100, 105])
def test_near_sidewalk_road_boundary_is_ambiguous(zone_map, y):
    # 경계(y=100)에서 5px 이내: 보도로도 차도로도 margin(8px) 안쪽이 아님.
    assert zone_map.classify((50, y), MARGIN) == (None, None)


def test_exactly_margin_inside_counts_as_inside(zone_map):
    # 경계에서 정확히 8px 안쪽 (거리 >= margin_px).
    assert zone_map.classify((50, 92), MARGIN) == ("sidewalk", "sidewalk_top")
    assert zone_map.classify((50, 108), MARGIN) == ("road", "road_bottom")


def test_outside_every_zone_is_none(zone_map):
    assert zone_map.classify((500, 500), MARGIN) == (None, None)


def test_zero_margin_removes_ambiguous_band(zone_map):
    assert zone_map.classify((50, 97), 0) == ("sidewalk", "sidewalk_top")
    assert zone_map.classify((50, 103), 0) == ("road", "road_bottom")


def test_crosswalk_edge_inside_road_falls_back_to_road(zone_map):
    # 횡단보도 가장자리에서 3px 안쪽: 횡단보도로는 margin 미달이지만
    # 겹쳐 있는 차도 다각형으로는 충분히 안쪽이라 명세(docs/04 2절)대로 "차도"가 돼요.
    assert zone_map.classify((153, 200), MARGIN) == ("road", "road_bottom")


def test_same_type_picks_deepest_zone(zone_data):
    # 같은 type의 구역이 겹치면 더 안쪽 깊이 들어가 있는 구역 이름을 돌려줘요.
    # sidewalk_top(x 0~400)과 x 300~400 구간이 겹치는 두 번째 보도.
    zone_data["zones"].append(
        {"name": "sidewalk_right", "type": "sidewalk",
         "polygon": [[300, 0], [500, 0], [500, 100], [300, 100]]})
    zm = ZoneMap.from_dict(zone_data)
    # (390, 50): top 경계까지 10px, right 경계까지 50px → right
    assert zm.classify((390, 50), MARGIN) == ("sidewalk", "sidewalk_right")
    # (310, 50): top 경계까지 50px, right 경계까지 10px → top
    assert zm.classify((310, 50), MARGIN) == ("sidewalk", "sidewalk_top")


# ---------- 기준선 쪽 판정: line_side ----------

def test_line_side_east_is_positive(zone_map):
    assert zone_map.line_side("L1", (230, 50), MARGIN) == 1
    assert zone_map.line_side("L1", (170, 50), MARGIN) == -1


@pytest.mark.parametrize("x", [193, 200, 207])
def test_line_side_too_close_is_zero(zone_map, x):
    assert zone_map.line_side("L1", (x, 50), MARGIN) == 0


def test_line_side_exactly_margin_away_counts(zone_map):
    assert zone_map.line_side("L1", (208, 50), MARGIN) == 1
    assert zone_map.line_side("L1", (192, 50), MARGIN) == -1


def test_line_side_does_not_depend_on_point_order(zone_data):
    # p1, p2를 반대로 적어도 "동쪽이 +"라는 뜻은 그대로.
    zone_data["lines"][0]["p1"], zone_data["lines"][0]["p2"] = [200, 100], [200, 0]
    zm = ZoneMap.from_dict(zone_data)
    assert zm.line_side("L1", (230, 50), MARGIN) == 1


def test_line_side_positive_west_flips_sign(zone_data):
    zone_data["lines"][0]["positive"] = "west"
    zm = ZoneMap.from_dict(zone_data)
    assert zm.line_side("L1", (230, 50), MARGIN) == -1
    assert zm.line_side("L1", (170, 50), MARGIN) == 1


def test_line_side_north_south_use_image_coordinates(zone_data):
    # 이미지 좌표는 아래로 갈수록 y가 커져요. 북쪽 = 화면 위쪽 = y가 작은 쪽.
    zone_data["lines"] = [{"name": "H", "p1": [0, 50], "p2": [400, 50], "positive": "north"}]
    zm = ZoneMap.from_dict(zone_data)
    assert zm.line_side("H", (100, 20), MARGIN) == 1
    assert zm.line_side("H", (100, 80), MARGIN) == -1


def test_line_side_on_slanted_line(zone_data):
    # 45도 기울어진 선 y = x. 동쪽이 +이면 선의 오른쪽 아래가 아니라 "x가 큰 쪽"이 +.
    zone_data["lines"] = [{"name": "D", "p1": [0, 0], "p2": [100, 100], "positive": "east"}]
    zm = ZoneMap.from_dict(zone_data)
    assert zm.line_side("D", (80, 20), MARGIN) == 1
    assert zm.line_side("D", (20, 80), MARGIN) == -1


@pytest.mark.parametrize("point", [(230, 150), (170, 150), (230, -20)])
def test_line_side_beyond_segment_ends_is_zero(zone_map, point):
    # L1은 y 0~100 구간의 선분. 그 끝을 넘어선 곳(차도 등)은 선의 연장선 옆이라도 판단하지 않아요.
    assert zone_map.line_side("L1", point, MARGIN) == 0


def test_line_side_at_segment_end_still_counts(zone_map):
    assert zone_map.line_side("L1", (230, 100), MARGIN) == 1
    assert zone_map.line_side("L1", (230, 0), MARGIN) == 1


def test_unknown_line_name_raises(zone_map):
    with pytest.raises(KeyError):
        zone_map.line_side("NOPE", (0, 0), MARGIN)


# ---------- 불러오기와 잘못된 구역 파일 ----------

def test_load_from_json_file(zone_file):
    zm = ZoneMap.load(zone_file)
    assert zm.stream_id == "TEST"
    assert zm.image_size == (400, 300)
    assert zm.classify((50, 50), MARGIN) == ("sidewalk", "sidewalk_top")


def test_unknown_zone_type_raises(zone_data):
    zone_data["zones"][0]["type"] = "grass"
    with pytest.raises(ValueError, match="type"):
        ZoneMap.from_dict(zone_data)


def test_polygon_with_two_points_raises(zone_data):
    zone_data["zones"][0]["polygon"] = [[0, 0], [10, 10]]
    with pytest.raises(ValueError, match="polygon"):
        ZoneMap.from_dict(zone_data)


def test_duplicate_zone_name_raises(zone_data):
    zone_data["zones"][1]["name"] = "sidewalk_top"
    with pytest.raises(ValueError, match="sidewalk_top"):
        ZoneMap.from_dict(zone_data)


def test_line_parallel_to_positive_direction_raises(zone_data):
    # 가로로 누운 선에는 "동쪽"이 선의 어느 쪽인지 정할 수 없어요.
    zone_data["lines"] = [{"name": "H", "p1": [0, 50], "p2": [400, 50], "positive": "east"}]
    with pytest.raises(ValueError, match="positive"):
        ZoneMap.from_dict(zone_data)


def test_line_with_same_endpoints_raises(zone_data):
    zone_data["lines"] = [{"name": "P", "p1": [10, 10], "p2": [10, 10], "positive": "east"}]
    with pytest.raises(ValueError, match="p1"):
        ZoneMap.from_dict(zone_data)
