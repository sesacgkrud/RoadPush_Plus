"""이벤트 엔진: 프레임마다 추적 결과를 받아 이벤트를 확정·종료해요.

명세: docs/04_이벤트엔진_명세.md. 인터페이스: docs/02_아키텍처.md 5절.

- GPU와 Ultralytics를 쓰지 않아요. 추적 로그만 있으면 돌아가요.
- 시간 규칙은 모두 초(media_ts)로 재요. 분석 FPS를 바꿔도 같은 뜻이 돼요.
- 들어 있는 것: E1 보행자 차도 이탈(4절), E2 보도 점유(5절), E1+E2 묶음(6절), C1 통행량(7절).
  E3 이륜차 보도 주행(8절, 선택)은 아직 없어요.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from rp_plus.config import params_id
from rp_plus.zones import Point, ZoneMap, foot_point

# 0.1초씩 더한 시각은 1.6 - 1.0 = 0.6000000000000001 처럼 아주 조금 어긋나요.
# "0.6초 이상"을 판단할 때 이 오차 때문에 한 프레임 늦어지지 않게 여유를 둬요.
EPS = 1e-6

PERSON = "person"
VEHICLES = frozenset({"car", "motorcycle", "bus", "truck"})   # E2 대상 (docs/04 5절)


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


class E2State(Enum):
    """차량 ID 하나의 E2 상태 (docs/04 5절의 상태 그림과 같은 이름)."""

    OUT = "밖"            # 보도에 있지 않음
    DWELLING = "체류"     # 보도에 들어와 머무는 중. 아직 확정 전
    OCCUPYING = "점유"    # E2 진행 중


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

    # 새 ID 관찰 기간과 놓친 ID 정리에 쓰는 시각
    first_seen_ts: float | None = None    # 처음 보인 시각. None이면 "놓쳐서 정리된 상태"
    last_seen_ts: float = 0.0             # 마지막으로 보인 시각

    # C1: 기준선 이름마다 따로 기억해요
    line_seen: dict[str, int] = field(default_factory=dict)       # 가장 최근에 확인된 쪽 (+1/-1)
    line_counted: dict[str, int] = field(default_factory=dict)    # 마지막으로 "센" 통과 뒤의 쪽
    line_flip_ts: dict[str, float] = field(default_factory=dict)  # 쪽이 마지막으로 바뀐 시각


@dataclass
class _VehicleTrack:
    """차량 ID 하나에 대해 엔진이 기억하는 것."""

    state: E2State = E2State.OUT
    enter_ts: float = 0.0                 # 보도에 들어온 시각 (체류 시작)
    last_on_ts: float = 0.0               # 마지막으로 "보도에 있다"고 본 시각
    last_seen_ts: float = 0.0             # 마지막으로 화면에 보인 시각
    zone_name: str | None = None          # 머무는 보도 이름
    foot: Point | None = None             # 마지막으로 보도에 있을 때의 발 위치 (E1+E2 거리 계산용)
    event: dict | None = None             # 진행 중인 E2


class EventEngine:
    """카메라(Stream) 한 대의 이벤트 판정기."""

    def __init__(self, stream_id: str, zone_map: ZoneMap, params: dict):
        self.stream_id = stream_id
        self.zone_map = zone_map
        self.params = params
        self.params_id = params_id(params)
        self._people: dict[int, _PersonTrack] = {}
        self._vehicles: dict[int, _VehicleTrack] = {}
        self._counters: dict[str, int] = {}

    # ---------- 바깥에서 부르는 것 ----------

    def update(self, frame_idx: int, media_ts: float, dets: list[Detection]) -> list[dict]:
        """프레임 하나를 처리하고, 이번 프레임에서 새로 확정·종료된 이벤트를 돌려줘요.

        돌려주는 dict에는 "change" 키가 있어요.
        - "confirmed"(확정), "ended"(종료): E1·E2·E1E2 이벤트. 같은 이벤트가 확정 때 한 번,
          종료 때 한 번(end_ts가 채워져서) 나와요.
        - "counted": C1 통행량 한 건 (line, direction, track_id, ts).

        min_conf보다 낮은 탐지는 엔진에게 "안 보인 것"과 같아요.

        처리 순서: ① 차량(E2) → ② 오래 안 보인 차량 정리 → ③ 사람(E1, C1) → ④ 놓친 사람 정리.
        사람을 차량 뒤에 보는 이유는, E1이 확정되는 순간 "지금 진행 중인 E2"를
        정확히 알아야 E1+E2로 묶을 수 있기 때문이에요.
        """
        usable = [d for d in dets if d.conf >= self.params["min_conf"]]
        changes: list[dict] = []

        for det in usable:
            if det.cls_name in VEHICLES:
                foot = foot_point(det.xyxy)
                zone_type, zone_name = self.zone_map.classify(foot, self.params["margin_px"])
                track = self._vehicles.setdefault(det.track_id, _VehicleTrack())
                changes += self._step_e2(det, track, frame_idx, media_ts, zone_type, zone_name, foot)

        changes += self._sweep_e2(media_ts)

        for det in usable:
            if det.cls_name == PERSON:
                track = self._people.setdefault(det.track_id, _PersonTrack())
                if track.first_seen_ts is None:
                    track.first_seen_ts = media_ts
                track.last_seen_ts = media_ts
                if media_ts - track.first_seen_ts < self.params["min_track_age_sec"] - EPS:
                    continue       # 새 ID 관찰 기간: 보기만 하고 판정에는 쓰지 않아요 (T14)
                foot = foot_point(det.xyxy)
                zone_type, zone_name = self.zone_map.classify(foot, self.params["margin_px"])
                changes += self._step_e1(det, track, frame_idx, media_ts, zone_type, zone_name, foot)
                changes += self._step_c1(det, track, media_ts, foot)

        changes += self._sweep_people(media_ts)
        return changes

    def finish(self, media_ts: float) -> list[dict]:
        """영상 끝: 아직 진행 중인 이벤트를 media_ts 시각으로 종료 처리해요."""
        changes = []
        for vehicle in self._vehicles.values():
            if vehicle.state == E2State.OCCUPYING:
                changes.append(self._end_e2(vehicle, end_ts=media_ts, reason="video_end"))
            vehicle.state = E2State.OUT
        for person in self._people.values():
            if person.state == E1State.CONFIRMED:
                changes.append(self._end_e1(person, end_ts=media_ts, reason="video_end"))
                person.state = E1State.UNKNOWN
        return changes

    def e1_state(self, track_id: int) -> E1State:
        """사람 ID의 현재 E1 상태 (테스트·디버깅용)."""
        track = self._people.get(track_id)
        return track.state if track else E1State.UNKNOWN

    def e2_state(self, track_id: int) -> E2State:
        """차량 ID의 현재 E2 상태 (테스트·디버깅용)."""
        track = self._vehicles.get(track_id)
        return track.state if track else E2State.OUT

    # ---------- E1 상태 기계 ----------

    def _step_e1(self, det: Detection, track: _PersonTrack, frame_idx: int, ts: float,
                 zone_type: str | None, zone_name: str | None, foot: Point) -> list[dict]:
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
                    "E1", det.track_id, det.cls_name,
                    start_ts=track.cand_start_ts, confirm_ts=ts, confirm_frame_idx=frame_idx,
                    zone_from=track.sidewalk_name, zone_to=track.cand_zone,
                )
                changes = [dict(track.event, change="confirmed")]
                link = self._link_e1_to_e2(track.event, foot)
                if link is not None:
                    changes.append(dict(link, change="confirmed"))
                return changes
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

    def _sweep_people(self, ts: float) -> list[dict]:
        """lost_sec 이상 안 보인 사람 ID의 진행 중 상태를 정리해요 (T15).

        정리한 뒤 같은 ID가 다시 나타나면 새 ID처럼 관찰 기간부터 다시 시작해요.
        단, E1 쿨다운만은 남겨 둬요. 잠깐 놓쳤다 다시 잡힌 같은 사람으로
        E1이 연달아 생기는 것을 막기 위해서예요.
        """
        changes = []
        for track_id, track in list(self._people.items()):
            if ts - track.last_seen_ts < self.params["lost_sec"] - EPS:
                continue
            if track.first_seen_ts is not None:
                if track.state == E1State.CONFIRMED:
                    changes.append(self._end_e1(track, end_ts=track.last_seen_ts, reason="lost"))
                track = _PersonTrack(cooldown_until=track.cooldown_until, last_seen_ts=track.last_seen_ts)
                self._people[track_id] = track
            if ts >= track.cooldown_until - EPS:
                del self._people[track_id]     # 쿨다운까지 끝났으면 더 기억할 것이 없어요
        return changes

    # ---------- C1 통행량 ----------

    def _step_c1(self, det: Detection, track: _PersonTrack, ts: float, foot: Point) -> list[dict]:
        """사람 한 명이 기준선을 넘었는지 확인해요 (docs/04 7절).

        "확인된 쪽"이 바뀌면 통과예요. 다만 선 위에서 왔다 갔다 하는 사람을 여러 번 세지 않도록,
        쪽이 바뀐 지 c1_reverse_ignore_sec 안에 또 바뀐 것은 바로 세지 않아요 (T13).
        그 뒤로 조용히 그쪽에 머물면(그 시간만큼 더 바뀌지 않으면) 그때 한 건으로 세요.
        """
        ignore_sec = self.params["c1_reverse_ignore_sec"]
        changes = []
        for name in self.zone_map.lines:
            side = self.zone_map.line_side(name, foot, self.params["c1_margin_px"])
            if side == 0:
                continue                       # 선에 너무 가깝거나 선분 끝 바깥: 판단 보류
            if name not in track.line_counted:
                track.line_seen[name] = track.line_counted[name] = side   # 처음 확인된 쪽
                continue

            # 이번 프레임에서 쪽이 바뀌었으면, "그 전에 마지막으로 바뀐 때"부터의 시간을 봐요.
            quiet_since = track.line_flip_ts.get(name, -math.inf)
            if side != track.line_seen[name]:
                track.line_seen[name] = side
                track.line_flip_ts[name] = ts
            if side == track.line_counted[name]:
                continue                       # 센 뒤의 쪽에 그대로(또는 돌아와) 있음
            if side == track.line_seen[name] and track.line_flip_ts[name] != ts:
                quiet_since = track.line_flip_ts[name]   # 바뀐 뒤 계속 이쪽에 머무는 중
            if ts - quiet_since >= ignore_sec - EPS:
                track.line_counted[name] = side
                changes.append({
                    "change": "counted",
                    "type": "C1",
                    "stream_id": self.stream_id,
                    "line": name,
                    "direction": "+" if side > 0 else "-",
                    "track_id": det.track_id,
                    "ts": ts,
                    "params_id": self.params_id,
                })
        return changes

    # ---------- E2 상태 기계 ----------

    def _step_e2(self, det: Detection, track: _VehicleTrack, frame_idx: int, ts: float,
                 zone_type: str | None, zone_name: str | None, foot: Point) -> list[dict]:
        """차량 한 대의 상태를 한 프레임만큼 진행해요."""
        track.last_seen_ts = ts

        # "보도에 있다"고 보는 경우: 보도로 판정됐거나, 이미 머무는 중인데 애매(경계 근처)일 때.
        # E1과 같은 원칙이에요: 애매는 이전 상태를 유지.
        on_sidewalk = zone_type == "sidewalk" or (zone_type is None and track.state != E2State.OUT)
        if not on_sidewalk:
            # 차도 등으로 나감: 여기서는 아무것도 안 해요.
            # last_on_ts가 멈춘 채 시간이 흐르면 _sweep_e2가 e2_end_gap_sec 뒤에 정리해요.
            return []

        if track.state == E2State.OUT:
            track.state = E2State.DWELLING
            track.enter_ts = ts
        track.last_on_ts = ts

        if zone_type != "sidewalk":
            return []      # 애매한 프레임에서는 머문 시간만 이어 가고, 확정은 하지 않아요.

        track.zone_name = zone_name
        track.foot = foot
        if track.state == E2State.DWELLING and ts - track.enter_ts >= self.params["e2_dwell_sec"] - EPS:
            track.state = E2State.OCCUPYING
            track.event = self._new_event(
                "E2", det.track_id, det.cls_name,
                start_ts=track.enter_ts, confirm_ts=ts, confirm_frame_idx=frame_idx,
                zone_from=None, zone_to=zone_name,
            )
            return [dict(track.event, change="confirmed")]
        return []

    def _sweep_e2(self, ts: float) -> list[dict]:
        """보도를 떠났거나 안 보인 지 e2_end_gap_sec 이상 된 차량을 정리해요.

        _step_e2는 탐지가 있는 프레임에서만 불려요. 차량이 화면에서 사라지면 불리지 않으니,
        "안 보임이 이어진 시간"은 여기서 프레임마다 따로 확인해요.
        """
        changes = []
        for track in self._vehicles.values():
            if track.state == E2State.OUT:
                continue
            if ts - track.last_on_ts < self.params["e2_end_gap_sec"] - EPS:
                continue       # 잠깐 가려진 것일 수 있으니 기다려요 (T10)
            if track.state == E2State.OCCUPYING:
                # 보도를 떠난 뒤에도 화면에 보였으면 "나감", 아예 안 보였으면 "놓침".
                reason = "left" if track.last_seen_ts > track.last_on_ts + EPS else "lost"
                changes.append(self._end_e2(track, end_ts=track.last_on_ts, reason=reason))
            track.state = E2State.OUT
        return changes

    def _end_e2(self, track: _VehicleTrack, end_ts: float, reason: str) -> dict:
        event = track.event
        event["end_ts"] = end_ts
        event["end_reason"] = reason
        track.event = None
        return dict(event, change="ended")

    # ---------- E1+E2 묶음 ----------

    def _link_e1_to_e2(self, e1: dict, e1_foot: Point) -> dict | None:
        """E1이 확정된 순간 진행 중인 E2가 있으면 E1E2 행을 하나 만들어요 (docs/04 6절).

        E1 행은 그대로 두고 행을 하나 더 만드는 이유: E1 총수와 "E2와 묶인 E1 수"를 둘 다 세기 위해서예요.
        E2가 여러 개면 E1 발 위치에서 가장 가까운 차량을 고르고,
        link_max_dist_px가 정해져 있으면 그 거리 안의 차량만 인정해요.
        """
        max_dist = self.params["link_max_dist_px"]
        nearest: _VehicleTrack | None = None
        nearest_dist = math.inf
        for vehicle in self._vehicles.values():
            if vehicle.state != E2State.OCCUPYING:
                continue
            dist = math.dist(e1_foot, vehicle.foot)
            if max_dist is not None and dist > max_dist:
                continue
            if dist < nearest_dist:
                nearest, nearest_dist = vehicle, dist
        if nearest is None:
            return None
        link = self._new_event(
            "E1E2", e1["track_id"], e1["cls_name"],
            start_ts=e1["start_ts"], confirm_ts=e1["confirm_ts"],
            confirm_frame_idx=e1["confirm_frame_idx"],
            zone_from=e1["zone_from"], zone_to=e1["zone_to"],
        )
        link["linked_event_id"] = nearest.event["event_id"]
        return link

    # ---------- 이벤트 만들기 ----------

    def _new_event(self, type_: str, track_id: int, cls_name: str, *, start_ts: float,
                   confirm_ts: float, confirm_frame_idx: int,
                   zone_from: str | None, zone_to: str | None) -> dict:
        """docs/02 4.4절의 열 이름으로 이벤트 dict를 만들어요."""
        number = self._counters.get(type_, 0) + 1
        self._counters[type_] = number
        return {
            "event_id": f"{self.stream_id}-{type_}-{number:04d}",
            "stream_id": self.stream_id,
            "type": type_,
            "track_id": track_id,
            "cls_name": cls_name,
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
