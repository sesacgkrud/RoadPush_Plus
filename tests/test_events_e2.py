"""E2 보도 점유와 E1+E2 묶음 테스트 (docs/04 10절의 T8~T11 + 보충 사례).

가짜 구역 그림은 conftest.py, 대본 글자의 뜻은 helpers.py 참고. 분석 간격은 0.1초예요.
"""

import pytest

from helpers import confirmed, ended, play, play_many
from rp_plus.events import E2State, EventEngine


# ---------- docs/04 10절: E2 ----------

def test_t8_vehicle_on_sidewalk_for_12_sec_is_e2(engine):
    changes = play(engine, "S" * 120, cls_name="car")
    assert len(confirmed(changes)) == 1
    ev = confirmed(changes)[0]
    assert ev["type"] == "E2"
    assert ev["event_id"] == "TEST-E2-0001"
    assert ev["cls_name"] == "car"
    assert ev["start_ts"] == pytest.approx(0.0)      # 보도 진입
    assert ev["confirm_ts"] == pytest.approx(10.0)   # 진입 + 10초
    assert ev["end_ts"] is None
    assert ev["zone_to"] == "sidewalk_top"
    assert engine.e2_state(1) == E2State.OCCUPYING


def test_t9_vehicle_leaves_after_8_sec_is_not_e2(engine):
    changes = play(engine, "S" * 80 + "." * 40, cls_name="car")
    assert changes == []
    assert engine.e2_state(1) == E2State.OUT


def test_t10_one_second_occlusion_keeps_e2(engine):
    changes = play(engine, "S" * 110 + "." * 10 + "S" * 20, cls_name="car")
    assert len(confirmed(changes)) == 1
    assert ended(changes) == []
    assert engine.e2_state(1) == E2State.OCCUPYING


# ---------- 보충: E2 종료 ----------

def test_e2_ends_when_vehicle_drives_off_sidewalk(engine):
    # 보도 0~10.9초 → 차도 11.0초부터. 보도를 떠난 지 2초가 되는 12.9초에 종료 보고.
    changes = play(engine, "S" * 110 + "R" * 19, cls_name="car")
    assert ended(changes) == []
    changes = play_from(engine, 129, "R", cls_name="car")
    assert len(ended(changes)) == 1
    ev = ended(changes)[0]
    assert ev["event_id"] == "TEST-E2-0001"
    assert ev["end_ts"] == pytest.approx(10.9)   # 마지막으로 보도에 있던 시각
    assert ev["end_reason"] == "left"
    assert engine.e2_state(1) == E2State.OUT


def test_e2_ends_when_vehicle_disappears(engine):
    changes = play(engine, "S" * 110 + "." * 30, cls_name="car")
    assert len(ended(changes)) == 1
    assert ended(changes)[0]["end_ts"] == pytest.approx(10.9)
    assert ended(changes)[0]["end_reason"] == "lost"


def test_finish_closes_ongoing_e2(engine):
    play(engine, "S" * 120, cls_name="car")
    closing = engine.finish(media_ts=12.0)
    assert len(closing) == 1
    assert closing[0]["type"] == "E2"
    assert closing[0]["end_ts"] == pytest.approx(12.0)
    assert closing[0]["end_reason"] == "video_end"
    assert engine.finish(media_ts=12.0) == []


# ---------- 보충: 체류 시간 세기 ----------

def test_short_gap_does_not_reset_dwell_clock(engine):
    # 보도 5초 → 차도 1초(< end_gap 2초) → 보도: 처음 진입한 0초부터 계속 세요.
    changes = play(engine, "S" * 50 + "R" * 10 + "S" * 60, cls_name="car")
    assert len(confirmed(changes)) == 1
    assert confirmed(changes)[0]["start_ts"] == pytest.approx(0.0)
    assert confirmed(changes)[0]["confirm_ts"] == pytest.approx(10.0)


def test_long_gap_resets_dwell_clock(engine):
    # 보도 5초 → 차도 2.5초(≥ end_gap) → 보도 8초: 두 번 다 10초에 못 미쳐요.
    changes = play(engine, "S" * 50 + "R" * 25 + "S" * 80, cls_name="car")
    assert changes == []


def test_ambiguous_frames_count_as_still_on_sidewalk(engine):
    # 보도에 들어온 뒤 경계선 위에 걸쳐 있는 동안은 "보도에 머무는 중"으로 봐요.
    # 확정은 다시 보도로 판정되는 첫 프레임(12.0초)에 해요.
    changes = play(engine, "S" * 50 + "A" * 70 + "S" * 5, cls_name="car")
    assert len(confirmed(changes)) == 1
    assert confirmed(changes)[0]["start_ts"] == pytest.approx(0.0)
    assert confirmed(changes)[0]["confirm_ts"] == pytest.approx(12.0)


def test_vehicle_that_starts_on_boundary_is_not_dwelling(engine):
    # 한 번도 보도로 판정된 적이 없으면 애매는 아무것도 아니에요.
    assert play(engine, "A" * 150, cls_name="car") == []
    assert engine.e2_state(1) == E2State.OUT


def test_vehicle_on_road_is_not_e2(engine):
    assert play(engine, "R" * 150, cls_name="car") == []


# ---------- 보충: 대상 거르기 ----------

@pytest.mark.parametrize("cls_name", ["car", "motorcycle", "bus", "truck"])
def test_e2_target_classes(engine, cls_name):
    changes = play(engine, "S" * 120, cls_name=cls_name)
    assert [c["type"] for c in confirmed(changes)] == ["E2"]


@pytest.mark.parametrize("cls_name", ["person", "bicycle"])
def test_non_target_classes_are_not_e2(engine, cls_name):
    assert play(engine, "S" * 120, cls_name=cls_name) == []


def test_low_confidence_vehicle_is_treated_as_not_seen(engine):
    assert play(engine, "S" * 120, cls_name="car", conf=0.2) == []


# ---------- docs/04 10절: E1+E2 ----------

def test_t11_e1_during_e2_makes_linked_row(engine):
    changes = play_many(engine, {
        1: ("car", "S" * 130),                              # 0초부터 보도 점유, 10.0초에 E2 확정
        2: ("person", "." * 100 + "S" * 10 + "R" * 10),     # 11.0초에 차도로, 11.6초에 E1 확정
    })
    assert [c["type"] for c in confirmed(changes)] == ["E2", "E1", "E1E2"]
    e2, e1, link = confirmed(changes)
    assert e1["type"] == "E1" and e1["linked_event_id"] is None   # E1 행은 그대로
    assert link["event_id"] == "TEST-E1E2-0001"
    assert link["linked_event_id"] == e2["event_id"]
    assert link["track_id"] == e1["track_id"] == 2
    assert link["start_ts"] == pytest.approx(e1["start_ts"])
    assert link["confirm_ts"] == pytest.approx(11.6)


# ---------- 보충: E1+E2 ----------

def test_e1_without_e2_has_no_link(engine):
    changes = play(engine, "S" * 10 + "R" * 10)
    assert [c["type"] for c in confirmed(changes)] == ["E1"]


def test_vehicle_still_dwelling_is_not_linked(engine):
    # 차가 보도에 온 지 1.6초밖에 안 됐을 때의 E1: 아직 E2가 아니라서 묶지 않아요.
    changes = play_many(engine, {
        1: ("car", "S" * 30),
        2: ("person", "S" * 10 + "R" * 10),
    })
    assert [c["type"] for c in confirmed(changes)] == ["E1"]


def test_ended_e2_is_not_linked(engine):
    changes = play_many(engine, {
        1: ("car", "S" * 110 + "R" * 60),                   # 12.9초에 E2 종료
        2: ("person", "." * 140 + "S" * 10 + "R" * 10),     # 15.6초에 E1 확정
    })
    assert [c["type"] for c in confirmed(changes)] == ["E2", "E1"]


def test_e2_hidden_within_end_gap_is_still_linked(engine):
    # 차가 1초 가려진 사이에 E1이 확정돼도, E2는 진행 중이라 묶어요.
    changes = play_many(engine, {
        1: ("car", "S" * 110 + "." * 10 + "S" * 10),        # 11.0~11.9초 가려짐
        2: ("person", "." * 100 + "S" * 10 + "R" * 10),     # 11.6초에 E1 확정
    })
    assert [c["type"] for c in confirmed(changes)] == ["E2", "E1", "E1E2"]


def test_nearest_e2_is_linked_when_there_are_two(engine):
    changes = play_many(engine, {
        1: ("car", "S" * 130),                              # 보도 왼쪽 (50, 50)
        2: ("truck", "U" * 130),                            # 보도 오른쪽 (350, 50)
        3: ("person", "." * 100 + "U" * 10 + "Q" * 10),     # 오른쪽 차도 (350, 200)로 내려감
    })
    e2_of_truck = next(c for c in confirmed(changes, "E2") if c["track_id"] == 2)
    link = confirmed(changes, "E1E2")
    assert len(link) == 1
    assert link[0]["linked_event_id"] == e2_of_truck["event_id"]


def test_link_max_dist_filters_far_e2(zone_map, params):
    # 사람 (350, 200)과 차 (50, 50)의 거리는 약 335px. 한도 200px이면 묶지 않아요.
    engine = EventEngine("TEST", zone_map, dict(params, link_max_dist_px=200))
    changes = play_many(engine, {
        1: ("car", "S" * 130),
        3: ("person", "." * 100 + "U" * 10 + "Q" * 10),
    })
    assert [c["type"] for c in confirmed(changes)] == ["E2", "E1"]


def test_link_max_dist_keeps_near_e2(zone_map, params):
    # 사람 (350, 200)과 차 (350, 50)의 거리는 150px. 한도 200px 안이라 묶어요.
    engine = EventEngine("TEST", zone_map, dict(params, link_max_dist_px=200))
    changes = play_many(engine, {
        2: ("car", "U" * 130),
        3: ("person", "." * 100 + "U" * 10 + "Q" * 10),
    })
    assert [c["type"] for c in confirmed(changes)] == ["E2", "E1", "E1E2"]


# ---------- 이 파일에서만 쓰는 도구 ----------

def play_from(engine, first_frame: int, script: str, cls_name: str):
    """앞에서 play로 넣은 프레임 뒤에 이어서 넣어요."""
    from helpers import DT, det_at

    out = []
    for k, spot in enumerate(script):
        i = first_frame + k
        dets = [] if spot == "." else [det_at(spot, cls_name=cls_name)]
        out += engine.update(frame_idx=i * 3, media_ts=round(i * DT, 3), dets=dets)
    return out
