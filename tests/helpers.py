"""이벤트 테스트가 같이 쓰는 도구.

상황을 "대본"으로 적어요. 대본의 글자 하나 = 프레임 하나(0.1초):

    S = 보도 왼쪽 한가운데      U = 보도 오른쪽 한가운데
    R = 차도 왼쪽 한가운데      Q = 차도 오른쪽 한가운데
    C = 횡단보도 한가운데
    A = 보도와 차도의 경계선 위(애매)
    L = 보도 위, 기준선 L1(x=200)에서 3px 떨어진 곳(선에 너무 가까움)
    . = 이 프레임에는 안 보임

기준선 L1은 보도 한가운데(x=200)를 세로로 지나고 동쪽이 +예요.
그래서 S(왼쪽)는 − 쪽, U(오른쪽)는 + 쪽이에요.

가짜 구역 그림은 conftest.py 참고.
"""

from rp_plus.events import Detection, EventEngine

DT = 0.1
SPOTS = {
    "S": (50, 50),
    "U": (350, 50),
    "R": (50, 200),
    "Q": (350, 200),
    "C": (200, 200),
    "A": (50, 100),
    "L": (203, 50),
}


def det_at(spot: str, track_id: int = 1, cls_name: str = "person", conf: float = 0.9) -> Detection:
    """발 위치가 SPOTS[spot]에 오도록 박스를 만들어요."""
    x, y = SPOTS[spot]
    return Detection(track_id=track_id, cls_name=cls_name, conf=conf, xyxy=(x - 10, y - 40, x + 10, y))


def play_many(engine: EventEngine, cast: dict[int, tuple[str, str]]) -> list[dict]:
    """여러 대상을 한꺼번에 움직여요. cast = {track_id: (클래스 이름, 대본)}.

    대본 길이가 다르면 짧은 쪽은 끝난 뒤 안 보이는 것으로 쳐요.
    엔진이 돌려준 이벤트 변화를 모두 모아 돌려줘요.
    """
    out = []
    n_frames = max(len(script) for _cls, script in cast.values())
    for i in range(n_frames):
        dets = []
        for track_id, (cls_name, script) in cast.items():
            spot = script[i] if i < len(script) else "."
            if spot != ".":
                dets.append(det_at(spot, track_id=track_id, cls_name=cls_name))
        out += engine.update(frame_idx=i * 3, media_ts=round(i * DT, 3), dets=dets)
    return out


def play(engine: EventEngine, script: str, cls_name: str = "person", conf: float = 0.9) -> list[dict]:
    """대상 하나(track_id 1)를 대본대로 움직여요."""
    out = []
    for i, spot in enumerate(script):
        dets = [] if spot == "." else [det_at(spot, cls_name=cls_name, conf=conf)]
        out += engine.update(frame_idx=i * 3, media_ts=round(i * DT, 3), dets=dets)
    return out


def confirmed(changes, type_=None):
    return [c for c in changes if c["change"] == "confirmed" and type_ in (None, c["type"])]


def counted(changes):
    """C1 통행량 기록만 골라요."""
    return [c for c in changes if c["change"] == "counted"]


def ended(changes, type_=None):
    return [c for c in changes if c["change"] == "ended" and type_ in (None, c["type"])]
