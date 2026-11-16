"""C1 통행량 테스트 (docs/04 10절의 T12, T13 + 보충).

가짜 구역 그림은 conftest.py, 대본 글자의 뜻은 helpers.py 참고. 분석 간격은 0.1초예요.
기준선 L1은 보도 한가운데(x=200)를 세로로 지나고 동쪽이 +예요: S는 − 쪽, U는 + 쪽.
"""

import pytest

from helpers import counted, play


# ---------- docs/04 10절 ----------

def test_t12_crossing_from_plus_to_minus_is_counted_once(engine):
    changes = play(engine, "U" * 10 + "S" * 10)
    assert len(counted(changes)) == 1
    row = counted(changes)[0]
    assert row["type"] == "C1"
    assert row["stream_id"] == "TEST"
    assert row["line"] == "L1"
    assert row["direction"] == "-"
    assert row["track_id"] == 1
    assert row["ts"] == pytest.approx(1.0)


def test_t13_going_back_and_forth_every_0_5_sec_is_counted_once(engine):
    changes = play(engine, "U" * 10 + ("S" * 5 + "U" * 5) * 6)
    assert len(counted(changes)) == 1
    assert counted(changes)[0]["direction"] == "-"


# ---------- 보충: 방향과 다시 세기 ----------

def test_crossing_from_minus_to_plus(engine):
    changes = play(engine, "S" * 10 + "U" * 10)
    assert [c["direction"] for c in counted(changes)] == ["+"]


def test_crossing_back_after_quiet_time_is_counted_again(engine):
    # 1.0초에 − 로 통과, 3초 뒤인 4.0초에 + 로 다시 통과: 둘 다 진짜 통과예요.
    changes = play(engine, "U" * 10 + "S" * 30 + "U" * 10)
    assert [(c["direction"], pytest.approx(c["ts"])) for c in counted(changes)] == [("-", 1.0), ("+", 4.0)]


def test_quick_return_is_counted_late_if_person_stays(engine):
    # 1.0초에 − 로 통과 → 0.5초 만에 + 로 돌아와 계속 머묾.
    # 돌아온 직후에는 "왔다 갔다"일 수 있어 세지 않고, 2초 동안 조용하면(3.5초) 그때 세요.
    changes = play(engine, "U" * 10 + "S" * 5 + "U" * 30)
    assert [(c["direction"], pytest.approx(c["ts"])) for c in counted(changes)] == [("-", 1.0), ("+", 3.5)]


# ---------- 보충: 세지 않는 경우 ----------

def test_standing_too_close_to_line_is_not_a_crossing(engine):
    # + 쪽에 있다가 선에서 3px 떨어진 곳에 서 있음: 넘어갔다고 보지 않아요.
    assert counted(play(engine, "U" * 10 + "L" * 20)) == []


def test_crossing_is_counted_when_other_side_is_confirmed(engine):
    # 선 근처에서 머뭇거리다 반대쪽에 확실히 들어선 순간(2.0초)에 세요.
    changes = play(engine, "U" * 10 + "L" * 10 + "S" * 5)
    assert [pytest.approx(c["ts"]) for c in counted(changes)] == [2.0]


def test_vehicle_crossing_line_is_not_counted(engine):
    assert counted(play(engine, "U" * 10 + "S" * 10, cls_name="car")) == []


def test_crossing_beyond_line_ends_is_not_counted(engine):
    # 차도(Q → R)에서 기준선의 연장선을 지나가도 통행량이 아니에요.
    assert counted(play(engine, "Q" * 10 + "R" * 10)) == []


def test_low_confidence_person_is_not_counted(engine):
    assert counted(play(engine, "U" * 10 + "S" * 10, conf=0.2)) == []


def test_new_id_side_during_observation_is_not_used(engine):
    # + 쪽에 0.3초만 보였다가 − 쪽으로: 관찰 기간이 끝났을 때 처음 본 쪽이 − 라서 통과가 아니에요.
    assert counted(play(engine, "U" * 3 + "S" * 10)) == []


def test_lost_id_forgets_its_side(engine):
    # + 쪽에서 1.5초 사라졌다가 − 쪽에 다시 나타남: 선을 넘는 것을 본 적이 없으니 세지 않아요.
    assert counted(play(engine, "U" * 10 + "." * 15 + "S" * 10)) == []


def test_two_people_are_counted_separately(engine):
    from helpers import play_many

    changes = play_many(engine, {
        1: ("person", "U" * 10 + "S" * 10),
        2: ("person", "S" * 10 + "U" * 10),
    })
    assert sorted((c["track_id"], c["direction"]) for c in counted(changes)) == [(1, "-"), (2, "+")]
