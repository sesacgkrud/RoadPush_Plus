"""E1 보행자 차도 이탈 테스트 (docs/04 10절의 T1~T7 + 보충 사례).

가짜 구역 그림은 conftest.py 참고. 분석 간격은 0.1초예요.

각 테스트는 "대본"으로 상황을 적어요. 대본의 글자 하나 = 프레임 하나(0.1초):
    S = 보도 한가운데,  R = 차도 한가운데,  C = 횡단보도 한가운데,
    A = 보도와 차도의 경계선 위(애매),  . = 이 프레임에는 안 보임
"""

import pytest

from rp_plus.events import Detection, E1State, EventEngine

DT = 0.1
SPOTS = {
    "S": (50, 50),
    "R": (50, 200),
    "C": (200, 200),
    "A": (50, 100),
}


def det_at(spot: str, track_id: int = 1, cls_name: str = "person", conf: float = 0.9) -> Detection:
    """발 위치가 SPOTS[spot]에 오도록 박스를 만들어요."""
    x, y = SPOTS[spot]
    return Detection(track_id=track_id, cls_name=cls_name, conf=conf, xyxy=(x - 10, y - 40, x + 10, y))


def play(engine: EventEngine, script: str, **det_kwargs) -> list[dict]:
    """대본대로 프레임을 넣고, 엔진이 돌려준 이벤트 변화를 모두 모아요."""
    out = []
    for i, spot in enumerate(script):
        dets = [] if spot == "." else [det_at(spot, **det_kwargs)]
        out += engine.update(frame_idx=i * 3, media_ts=round(i * DT, 3), dets=dets)
    return out


def confirmed(changes):
    return [c for c in changes if c["change"] == "confirmed"]


def ended(changes):
    return [c for c in changes if c["change"] == "ended"]


@pytest.fixture
def engine(zone_map, params):
    return EventEngine("TEST", zone_map, params)


# ---------- docs/04 10절 ----------

def test_t1_sidewalk_then_road_confirms_after_0_6_sec(engine):
    changes = play(engine, "S" * 10 + "R" * 10)
    assert len(confirmed(changes)) == 1
    ev = confirmed(changes)[0]
    assert ev["type"] == "E1"
    assert ev["event_id"] == "TEST-E1-0001"
    assert ev["track_id"] == 1
    assert ev["start_ts"] == pytest.approx(1.0)      # 차도 진입
    assert ev["confirm_ts"] == pytest.approx(1.6)    # 진입 + 0.6초
    assert ev["end_ts"] is None
    assert ev["zone_from"] == "sidewalk_top"
    assert ev["zone_to"] == "road_bottom"


def test_t2_short_step_onto_road_is_cancelled(engine):
    changes = play(engine, "S" * 10 + "R" * 3 + "S" * 10)
    assert changes == []
    assert engine.e1_state(1) == E1State.SIDEWALK


def test_t3_crossing_via_crosswalk_is_not_e1(engine):
    changes = play(engine, "S" * 10 + "C" * 10 + "R" * 10)
    assert changes == []
    assert engine.e1_state(1) == E1State.OTHER


def test_t4_person_who_first_appears_on_road_is_not_e1(engine):
    changes = play(engine, "R" * 20)
    assert changes == []
    assert engine.e1_state(1) == E1State.OTHER


def test_t5_standing_on_boundary_does_not_flicker(engine):
    states = []
    for i, spot in enumerate("SA" * 15):
        changes = engine.update(i * 3, round(i * DT, 3), [det_at(spot)])
        assert changes == []
        states.append(engine.e1_state(1))
    assert set(states) == {E1State.SIDEWALK}


def test_t6_second_step_within_cooldown_is_not_a_new_e1(engine):
    changes = play(engine, "S" * 10 + "R" * 10 + "S" * 10 + "R" * 10)
    assert len(confirmed(changes)) == 1
    assert len(ended(changes)) == 1
    assert {c["event_id"] for c in changes} == {"TEST-E1-0001"}


def test_t7_ambiguous_frame_does_not_break_candidate(engine):
    # 차도 0.4초(1.0~1.3) → 애매 0.1초(1.4) → 차도 0.2초(1.5, 1.6)
    changes = play(engine, "S" * 10 + "R" * 4 + "A" + "R" * 2)
    assert len(confirmed(changes)) == 1
    assert confirmed(changes)[0]["start_ts"] == pytest.approx(1.0)
    assert confirmed(changes)[0]["confirm_ts"] == pytest.approx(1.6)


# ---------- 보충: 종료 ----------

def test_e1_ends_after_staying_back_on_sidewalk(engine):
    changes = play(engine, "S" * 10 + "R" * 10 + "S" * 10)
    assert len(ended(changes)) == 1
    ev = ended(changes)[0]
    assert ev["event_id"] == "TEST-E1-0001"
    assert ev["end_ts"] == pytest.approx(2.0)   # 보도로 돌아온 첫 시각
    assert ev["end_reason"] == "returned"
    assert engine.e1_state(1) == E1State.SIDEWALK


def test_e1_end_is_reported_only_after_end_sec(engine):
    # 보도로 돌아온 지 0.5초(2.0~2.5)까지는 아직 종료가 아니에요.
    changes = play(engine, "S" * 10 + "R" * 10 + "S" * 6)
    assert ended(changes) == []
    assert engine.e1_state(1) == E1State.CONFIRMED
    more = engine.update(999, 2.6, [det_at("S")])
    assert len(ended(more)) == 1


def test_brief_return_to_sidewalk_does_not_end_e1(engine):
    # 확정 뒤 보도에 0.3초만 올라왔다가 다시 차도로: 같은 이벤트가 이어져요.
    changes = play(engine, "S" * 10 + "R" * 10 + "S" * 3 + "R" * 10)
    assert len(confirmed(changes)) == 1
    assert ended(changes) == []
    assert engine.e1_state(1) == E1State.CONFIRMED


def test_e1_ends_immediately_when_entering_crosswalk(engine):
    changes = play(engine, "S" * 10 + "R" * 10 + "C" * 3)
    assert len(ended(changes)) == 1
    assert ended(changes)[0]["end_ts"] == pytest.approx(2.0)
    assert ended(changes)[0]["end_reason"] == "crosswalk"
    assert engine.e1_state(1) == E1State.OTHER


def test_candidate_cancelled_by_crosswalk(engine):
    changes = play(engine, "S" * 10 + "R" * 3 + "C" * 10 + "R" * 10)
    assert changes == []


def test_finish_closes_ongoing_e1(engine):
    play(engine, "S" * 10 + "R" * 10)
    closing = engine.finish(media_ts=2.0)
    assert len(closing) == 1
    assert closing[0]["change"] == "ended"
    assert closing[0]["end_ts"] == pytest.approx(2.0)
    assert closing[0]["end_reason"] == "video_end"
    assert engine.finish(media_ts=2.0) == []   # 두 번 불러도 다시 내보내지 않아요


# ---------- 보충: 쿨다운 ----------

def test_new_e1_allowed_after_cooldown(engine):
    # 첫 E1이 2.0초에 끝남 → 쿨다운 3초 → 5.0초 이후의 차도 진입은 새 E1.
    changes = play(engine, "S" * 10 + "R" * 10 + "S" * 35 + "R" * 10)
    ids = [c["event_id"] for c in confirmed(changes)]
    assert ids == ["TEST-E1-0001", "TEST-E1-0002"]
    assert confirmed(changes)[1]["start_ts"] == pytest.approx(5.5)


def test_staying_on_road_past_cooldown_opens_e1_then(engine):
    # 쿨다운 중(3.0초)에 차도로 내려가 계속 머무는 경우:
    # 쿨다운이 끝나는 5.0초부터 후보로 세기 시작해 5.6초에 확정.
    changes = play(engine, "S" * 10 + "R" * 10 + "S" * 10 + "R" * 30)
    second = confirmed(changes)[1]
    assert second["start_ts"] == pytest.approx(5.0)
    assert second["confirm_ts"] == pytest.approx(5.6)


# ---------- 보충: 대상 거르기 ----------

def test_non_person_is_ignored_for_e1(engine):
    assert play(engine, "S" * 10 + "R" * 10, cls_name="car") == []


def test_low_confidence_detection_is_not_used(engine):
    # min_conf(0.35)보다 낮은 탐지는 판정에 쓰지 않아요.
    assert play(engine, "S" * 10 + "R" * 10, conf=0.2) == []


def test_two_people_are_tracked_separately(engine):
    out = []
    for i in range(20):
        ts = round(i * DT, 3)
        walker = det_at("S" if i < 10 else "R", track_id=1)
        stayer = det_at("S", track_id=2)
        out += engine.update(i * 3, ts, [walker, stayer])
    assert [c["track_id"] for c in confirmed(out)] == [1]
    assert engine.e1_state(2) == E1State.SIDEWALK


def test_params_id_is_attached(engine, params):
    from rp_plus.config import params_id

    ev = confirmed(play(engine, "S" * 10 + "R" * 10))[0]
    assert ev["params_id"] == params_id(params)
