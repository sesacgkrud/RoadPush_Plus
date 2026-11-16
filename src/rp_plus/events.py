"""이벤트 엔진: 프레임마다 추적 결과를 받아 이벤트를 확정·종료해요.

명세: docs/04_이벤트엔진_명세.md. 인터페이스: docs/02_아키텍처.md 5절.

- GPU와 Ultralytics를 쓰지 않아요. 추적 로그만 있으면 돌아가요.
- 시간 규칙은 모두 초(media_ts)로 재요. 분석 FPS를 바꿔도 같은 뜻이 돼요.
- 지금 들어 있는 것: E1 보행자 차도 이탈 (docs/04 4절).
  아직 없는 것: min_track_age·lost 처리, E2, E1+E2, C1 (M2-4, M2-5에서 추가).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from rp_plus.config import params_id
from rp_plus.zones import ZoneMap, foot_point

# 0.1초씩 더한 시각은 1.6 - 1.0 = 0.6000000000000001 처럼 아주 조금 어긋나요.
# "0.6초 이상"을 판단할 때 이 오차 때문에 한 프레임 늦어지지 않게 여유를 둬요.
EPS = 1e-6

PERSON = "person"


@dataclass(frozen=True)
class Detection:
    """추적 결과 한 개. 온라인(파이프라인)·오프라인(추적 로그) 공통이에요."""

    track_id: int
    cls_name: str
    conf: float
    xyxy: tuple[float, float, float, float]


class E1State(Enum):
    """사람 ID 하나의 E1 상태 (docs/04 4절의 상태 그림과 같은 이름)."""

    UNKNOWN = "미정"      # 아직 어느 구역인지 한 번도 판정되지 않음
    SIDEWALK = "보도"     # 보도에 있음. 여기서 출발해야 E1이 될 수 있어요
    CANDIDATE = "후보"    # 보도에서 차도로 넘어감. 아직 확정 전
    CONFIRMED = "확정"    # E1 진행 중
    OTHER = "기타"        # 보도에서 온 게 아님 (처음부터 차도, 횡단보도로 건너는 중 등)


@dataclass
class _PersonTrack:
    """사람 ID 하나에 대해 엔진이 기억하는 것."""

    state: E1State = E1State.UNKNOWN
    sidewalk_name: str | None = None      # 마지막으로 있던 보도 이름 (zone_from)
    cand_start_ts: float = 0.0            # 후보 시작 = 차도로 처음 판정된 시각
    cand_zone: str | None = None          # 그때의 차도 이름 (zone_to)
    back_ts: float | None = None          # 확정 뒤 보도로 돌아온 첫 시각 (없으면 None)
    event: dict | None = None             # 진행 중인 E1
    cooldown_until: float = -math.inf     # 이 시각 전에는 새 E1을 열지 않음


class EventEngine:
    """카메라(Stream) 한 대의 이벤트 판정기."""

    def __init__(self, stream_id: str, zone_map: ZoneMap, params: dict):
        self.stream_id = stream_id
        self.zone_map = zone_map
        self.params = params
        self.params_id = params_id(params)
        self._people: dict[int, _PersonTrack] = {}
        self._counters: dict[str, int] = {}

    # ---------- 바깥에서 부르는 것 ----------

    def update(self, frame_idx: int, media_ts: float, dets: list[Detection]) -> list[dict]:
        """프레임 하나를 처리하고, 이번 프레임에서 새로 확정·종료된 이벤트를 돌려줘요.

        돌려주는 dict에는 "change" 키가 있어요: "confirmed"(확정) 또는 "ended"(종료).
        같은 이벤트가 확정 때 한 번, 종료 때 한 번(end_ts가 채워져서) 나와요.
        """
        changes: list[dict] = []
        for det in dets:
            if det.conf < self.params["min_conf"]:
                continue
            if det.cls_name == PERSON:
                zone_type, zone_name = self.zone_map.classify(foot_point(det.xyxy), self.params["margin_px"])
                track = self._people.setdefault(det.track_id, _PersonTrack())
                changes += self._step_e1(det, track, frame_idx, media_ts, zone_type, zone_name)
        return changes

    def finish(self, media_ts: float) -> list[dict]:
        """영상 끝: 아직 진행 중인 이벤트를 media_ts 시각으로 종료 처리해요."""
        changes = []
        for track in self._people.values():
            if track.state == E1State.CONFIRMED:
                changes.append(self._end_e1(track, end_ts=media_ts, reason="video_end"))
                track.state = E1State.UNKNOWN
        return changes

    def e1_state(self, track_id: int) -> E1State:
        """사람 ID의 현재 E1 상태 (테스트·디버깅용)."""
        track = self._people.get(track_id)
        return track.state if track else E1State.UNKNOWN

    # ---------- E1 상태 기계 ----------

    def _step_e1(self, det: Detection, track: _PersonTrack, frame_idx: int, ts: float,
                 zone_type: str | None, zone_name: str | None) -> list[dict]:
        """사람 한 명의 상태를 한 프레임만큼 진행해요."""
        if zone_type is None:
            # 애매(경계 근처): 어떤 상태에서도 아무것도 바꾸지 않아요.
            # 그래서 후보가 끊기지도 않고(T7), 경계에 서 있어도 깜빡이지 않아요(T5).
            return []

        state = track.state

        if state in (E1State.UNKNOWN, E1State.OTHER):
            if zone_type == "sidewalk":
                track.state = E1State.SIDEWALK
                track.sidewalk_name = zone_name
            else:
                track.state = E1State.OTHER
            return []

        if state == E1State.SIDEWALK:
            if zone_type == "sidewalk":
                track.sidewalk_name = zone_name
            elif zone_type == "crosswalk":
                track.state = E1State.OTHER
            elif ts >= track.cooldown_until - EPS:
                # 차도로 넘어감 → 후보. 쿨다운 중이면 보도 상태로 둔 채 기다려요.
                track.state = E1State.CANDIDATE
                track.cand_start_ts = ts
                track.cand_zone = zone_name
            return []

        if state == E1State.CANDIDATE:
            if zone_type == "sidewalk":
                track.state = E1State.SIDEWALK        # 잠깐 내려갔다 올라옴 → 취소 (T2)
                track.sidewalk_name = zone_name
            elif zone_type == "crosswalk":
                track.state = E1State.OTHER           # 정상 횡단 → 취소
            elif ts - track.cand_start_ts >= self.params["e1_confirm_sec"] - EPS:
                track.state = E1State.CONFIRMED
                track.back_ts = None
                track.event = self._new_event(
                    "E1", det,
                    start_ts=track.cand_start_ts, confirm_ts=ts, confirm_frame_idx=frame_idx,
                    zone_from=track.sidewalk_name, zone_to=track.cand_zone,
                )
                return [dict(track.event, change="confirmed")]
            return []

        # state == CONFIRMED
        if zone_type == "road":
            track.back_ts = None                      # 다시 차도 → 돌아온 시간 세기 취소
            return []
        if zone_type == "crosswalk":
            change = self._end_e1(track, end_ts=ts, reason="crosswalk")
            track.state = E1State.OTHER
            return [change]
        # 보도로 돌아옴: e1_end_sec 동안 이어져야 종료로 봐요.
        if track.back_ts is None:
            track.back_ts = ts
        if ts - track.back_ts >= self.params["e1_end_sec"] - EPS:
            change = self._end_e1(track, end_ts=track.back_ts, reason="returned")
            track.state = E1State.SIDEWALK
            track.sidewalk_name = zone_name
            return [change]
        return []

    def _end_e1(self, track: _PersonTrack, end_ts: float, reason: str) -> dict:
        event = track.event
        event["end_ts"] = end_ts
        event["end_reason"] = reason
        track.event = None
        track.back_ts = None
        track.cooldown_until = end_ts + self.params["e1_cooldown_sec"]
        return dict(event, change="ended")

    # ---------- 이벤트 만들기 ----------

    def _new_event(self, type_: str, det: Detection, *, start_ts: float, confirm_ts: float,
                   confirm_frame_idx: int, zone_from: str | None, zone_to: str | None) -> dict:
        """docs/02 4.4절의 열 이름으로 이벤트 dict를 만들어요."""
        number = self._counters.get(type_, 0) + 1
        self._counters[type_] = number
        return {
            "event_id": f"{self.stream_id}-{type_}-{number:04d}",
            "stream_id": self.stream_id,
            "type": type_,
            "track_id": det.track_id,
            "cls_name": det.cls_name,
            "start_ts": start_ts,
            "confirm_ts": confirm_ts,
            "end_ts": None,
            "zone_from": zone_from,
            "zone_to": zone_to,
            "linked_event_id": None,
            "evidence": None,
            "params_id": self.params_id,
            "confirm_frame_idx": confirm_frame_idx,   # 증거 이미지를 만들 프레임
            "end_reason": None,
        }
