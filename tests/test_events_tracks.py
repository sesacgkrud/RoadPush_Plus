"""새 ID 관찰 기간(min_track_age)과 놓친 ID 정리(lost) 테스트 (docs/04 10절의 T14, T15 + 보충).

가짜 구역 그림은 conftest.py, 대본 글자의 뜻은 helpers.py 참고. 분석 간격은 0.1초예요.
"""

import pytest

from helpers import confirmed, ended, play
from rp_plus.events import E1State


# ---------- min_track_age: 새 ID는 0.5초 동안 관찰만 ----------

def test_t14_new_id_seen_for_0_3_sec_on_road_makes_nothing(engine):
    assert play(engine, "R" * 3) == []
    assert engine.e1_state(1) == E1State.UNKNOWN


def test_new_id_stays_unknown_until_min_track_age(engine):
    play(engine, "S" * 5)                      # 0.0~0.4초: 아직 관찰 기간
    assert engine.e1_state(1) == E1State.UNKNOWN
    play_more(engine, 5, "S")                  # 0.5초: 이제 판정에 써요
    assert engine.e1_state(1) == E1State.SIDEWALK


def test_sidewalk_seen_only_during_observation_does_not_count_as_origin(engine):
    # 보도에 0.3초만 보였다가 차도로: 관찰 기간이 끝났을 때 이미 차도라 "보도에서 출발"로 보지 않아요.
    # (순간 오검출·ID가 새로 붙은 사람을 E1으로 잡지 않기 위한 규칙이에요.)
    changes = play(engine, "S" * 3 + "R" * 10)
    assert changes == []
    assert engine.e1_state(1) == E1State.OTHER


def test_vehicles_are_not_delayed_by_min_track_age(engine):
    # 차량의 체류 시간은 처음 보인 순간부터 세요 (T8: 확정 = 진입 + 10초).
    ev = confirmed(play(engine, "S" * 101, cls_name="car"))[0]
    assert ev["start_ts"] == pytest.approx(0.0)
    assert ev["confirm_ts"] == pytest.approx(10.0)


# ---------- lost: 1초 이상 안 보이면 정리 ----------

def test_t15_confirmed_id_disappears_and_e1_is_closed(engine):
    # 차도 1.0~1.9초 (1.6초 확정) → 사라짐. 마지막으로 본 1.9초에서 1초 뒤인 2.9초에 종료 처리.
    changes = play(engine, "S" * 10 + "R" * 10 + "." * 9)
    assert ended(changes) == []                # 2.8초까지는 아직 기다려요
    changes = play_more(engine, 29, ".")
    assert len(ended(changes)) == 1
    ev = ended(changes)[0]
    assert ev["event_id"] == "TEST-E1-0001"
    assert ev["end_ts"] == pytest.approx(1.9)  # 마지막으로 본 시각
    assert ev["end_reason"] == "lost"
    assert engine.e1_state(1) == E1State.UNKNOWN


def test_lost_e1_is_closed_only_once(engine):
    changes = play(engine, "S" * 10 + "R" * 10 + "." * 40)
    assert len(ended(changes)) == 1
    assert engine.finish(media_ts=6.0) == []


def test_short_occlusion_keeps_candidate(engine):
    # 후보 중 0.5초 가려졌다 다시 차도에서 보임(< lost 1초): 후보가 이어져 다시 보인 1.9초에 확정.
    changes = play(engine, "S" * 10 + "R" * 4 + "." * 5 + "R" * 3)
    assert len(confirmed(changes)) == 1
    assert confirmed(changes)[0]["start_ts"] == pytest.approx(1.0)
    assert confirmed(changes)[0]["confirm_ts"] == pytest.approx(1.9)


def test_candidate_is_dropped_when_lost(engine):
    # 후보 중 1.5초 사라졌다가 같은 ID가 차도에 다시 나타남: 새 ID처럼 처음부터 다시 봐요.
    changes = play(engine, "S" * 10 + "R" * 3 + "." * 15 + "R" * 20)
    assert changes == []
    assert engine.e1_state(1) == E1State.OTHER


def test_reappearing_id_goes_through_observation_again(engine):
    play(engine, "S" * 10 + "." * 15 + "S" * 3)
    assert engine.e1_state(1) == E1State.UNKNOWN


def test_cooldown_survives_lost(engine):
    # 첫 E1이 1.9초에 (놓쳐서) 끝남 → 쿨다운은 4.9초까지.
    # 같은 ID가 3.5초에 보도에 다시 나타나 4.5초에 차도로 내려가도 5.4초까지는 새 E1이 없어요.
    changes = play(engine, "S" * 10 + "R" * 10 + "." * 15 + "S" * 10 + "R" * 10)
    assert len(confirmed(changes)) == 1
    more = play_more(engine, 55, "R")          # 5.5초 = 쿨다운 끝(4.9) + 0.6초
    assert [c["event_id"] for c in confirmed(more)] == ["TEST-E1-0002"]


# ---------- 이 파일에서만 쓰는 도구 ----------

def play_more(engine, first_frame: int, script: str, cls_name: str = "person"):
    """앞에서 play로 넣은 프레임 뒤에 이어서 넣어요."""
    from helpers import DT, det_at

    out = []
    for k, spot in enumerate(script):
        i = first_frame + k
        dets = [] if spot == "." else [det_at(spot, cls_name=cls_name)]
        out += engine.update(frame_idx=i * 3, media_ts=round(i * DT, 3), dets=dets)
    return out
