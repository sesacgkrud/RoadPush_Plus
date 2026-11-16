"""구역(다각형)과 기준선, 그리고 "이 점이 어느 구역인가" 판정.

명세: docs/04_이벤트엔진_명세.md 2절, 파일 형식: docs/02_아키텍처.md 4.3절.

이 모듈은 GPU와 Ultralytics를 쓰지 않아요 (순수 Python + numpy/OpenCV).
좌표는 모두 원본 해상도 픽셀이고, 이미지 좌표라서 아래로 갈수록 y가 커져요.

수업 밖 기술: cv2.pointPolygonTest 로 다각형까지의 "부호 있는 거리"를 구해요.
확인한 버전: opencv-python 5.0.0 — pointPolygonTest(contour, pt, measureDist=True)는
안쪽이면 +거리, 바깥이면 -거리, 경계 위면 0을 돌려줘요.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# 구역이 겹칠 때의 우선순위. 앞에 있을수록 먼저예요 (docs/02 4.3절).
ZONE_PRIORITY = ("crosswalk", "sidewalk", "road")

# 기준선의 "positive" 값이 가리키는 방향 (이미지 좌표: 동쪽 = x 증가, 남쪽 = y 증가).
_DIRECTIONS = {
    "east": (1.0, 0.0),
    "west": (-1.0, 0.0),
    "south": (0.0, 1.0),
    "north": (0.0, -1.0),
}

Point = tuple[float, float]


def foot_point(xyxy) -> Point:
    """박스 (x1, y1, x2, y2)의 발 위치 = 아래 변의 가운데.

    박스 중심 대신 발 위치를 쓰는 이유: 키 큰 사람이나 버스는 몸통이 차도 위로
    걸쳐 보여도 실제로 땅을 딛는 곳은 박스 아래쪽이기 때문이에요.
    """
    x1, _y1, x2, y2 = xyxy
    return ((x1 + x2) / 2.0, float(y2))


@dataclass(frozen=True)
class Zone:
    name: str
    type: str            # "sidewalk" | "road" | "crosswalk"
    contour: np.ndarray  # cv2가 받는 모양 (N, 1, 2), float32

    def signed_distance(self, point: Point) -> float:
        """안쪽이면 +, 바깥이면 -, 값의 크기는 가장 가까운 변까지의 픽셀 거리."""
        return cv2.pointPolygonTest(self.contour, (float(point[0]), float(point[1])), True)


@dataclass(frozen=True)
class Line:
    name: str
    p1: Point
    p2: Point
    positive: str   # +1 쪽이 어느 방향인지 ("east" 등)
    normal: Point   # 선에 수직이고 +1 쪽을 향하는 길이 1짜리 벡터

    def signed_distance(self, point: Point) -> float:
        """선(양쪽으로 끝없이 늘인 직선)에서 +쪽으로 떨어진 거리. 반대쪽이면 음수."""
        return (point[0] - self.p1[0]) * self.normal[0] + (point[1] - self.p1[1]) * self.normal[1]

    def beside_segment(self, point: Point) -> bool:
        """점이 선분 p1~p2의 "옆"에 있는지 (선분 양 끝을 넘어서지 않았는지).

        점을 선 위로 수직으로 내렸을 때 그 자리가 p1과 p2 사이면 True예요.
        """
        dx, dy = self.p2[0] - self.p1[0], self.p2[1] - self.p1[1]
        t = ((point[0] - self.p1[0]) * dx + (point[1] - self.p1[1]) * dy) / (dx * dx + dy * dy)
        return 0.0 <= t <= 1.0


class ZoneMap:
    """카메라 한 대의 구역과 기준선 묶음."""

    def __init__(self, stream_id: str, image_size: tuple[int, int],
                 zones: list[Zone], lines: list[Line], notes: str = ""):
        self.stream_id = stream_id
        self.image_size = image_size
        self.zones = zones
        self.lines = {line.name: line for line in lines}
        self.notes = notes

    # ---------- 불러오기 ----------

    @classmethod
    def load(cls, path) -> "ZoneMap":
        """구역 JSON 파일(configs/zones/S0x.json)을 읽어요."""
        with Path(path).open(encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_dict(cls, data: dict) -> "ZoneMap":
        zones = [_parse_zone(z) for z in data.get("zones", [])]
        lines = [_parse_line(ln) for ln in data.get("lines", [])]
        _check_unique([z.name for z in zones], "zones")
        _check_unique([ln.name for ln in lines], "lines")
        width, height = data.get("image_size", (0, 0))
        return cls(
            stream_id=data.get("stream_id", ""),
            image_size=(int(width), int(height)),
            zones=zones,
            lines=lines,
            notes=data.get("notes", ""),
        )

    # ---------- 판정 ----------

    def classify(self, point: Point, margin_px: float) -> tuple[str | None, str | None]:
        """점이 속한 (구역 type, 구역 이름)을 돌려줘요.

        규칙 (docs/04 2절):
        1. 경계에서 margin_px 이상 안쪽으로 들어가 있는 구역만 후보예요.
        2. 후보가 여러 개면 crosswalk > sidewalk > road 순으로 골라요.
        3. 같은 type끼리 겹치면 더 깊이 들어가 있는 구역을 골라요.
        4. 후보가 없으면 (None, None) = "애매". 부르는 쪽은 이전 상태를 유지해요.
        """
        best_rank = len(ZONE_PRIORITY)
        best_dist = -math.inf
        best: Zone | None = None
        for zone in self.zones:
            dist = zone.signed_distance(point)
            if dist < margin_px:
                continue
            rank = ZONE_PRIORITY.index(zone.type)
            if rank < best_rank or (rank == best_rank and dist > best_dist):
                best_rank, best_dist, best = rank, dist, zone
        if best is None:
            return (None, None)
        return (best.type, best.name)

    def line_side(self, line_name: str, point: Point, margin_px: float) -> int:
        """점이 기준선의 어느 쪽인지: +1 / -1 / 0(선에서 margin_px 안이라 판단 보류).

        선분의 양 끝을 넘어선 곳에 있는 점도 0이에요. 보도 위에 그은 기준선의 연장선을
        차도에서 지나간 사람까지 통행량으로 세지 않기 위해서예요.
        """
        line = self.lines[line_name]
        if not line.beside_segment(point):
            return 0
        dist = line.signed_distance(point)
        if dist >= margin_px:
            return 1
        if dist <= -margin_px:
            return -1
        return 0

    def out_of_image(self) -> list[str]:
        """image_size 밖으로 나간 점이 있는 구역·기준선 이름. 좌표를 잘못 적었는지 확인하는 용도예요."""
        width, height = self.image_size
        if not width or not height:
            return []
        names = []
        for zone in self.zones:
            pts = zone.contour.reshape(-1, 2)
            if (pts < 0).any() or (pts[:, 0] > width).any() or (pts[:, 1] > height).any():
                names.append(zone.name)
        for line in self.lines.values():
            if any(not (0 <= x <= width and 0 <= y <= height) for x, y in (line.p1, line.p2)):
                names.append(line.name)
        return names


# ---------- 그리기 (구역 미리보기, 증거 이미지) ----------

# 구역 type별 색 (OpenCV는 파랑·초록·빨강 순서예요).
ZONE_COLORS = {
    "sidewalk": (80, 200, 80),     # 초록
    "road": (200, 120, 60),        # 파랑
    "crosswalk": (0, 215, 255),    # 노랑
}
LINE_COLOR = (255, 0, 255)         # 자홍


def draw_zones(image: np.ndarray, zone_map: ZoneMap, alpha: float = 0.35, labels: bool = True) -> np.ndarray:
    """이미지 위에 구역(반투명 색)과 기준선을 그린 새 이미지를 돌려줘요. 원본은 바꾸지 않아요.

    - 겹친 구역은 판정 우선순위와 같게, 우선순위가 높은 것(횡단보도)이 위에 보여요.
    - 기준선에는 + 쪽을 가리키는 짧은 화살표를 붙여요.
    """
    out = image.copy()
    overlay = image.copy()
    # 우선순위가 낮은 것부터 칠해야 높은 것이 위에 남아요.
    for zone in sorted(zone_map.zones, key=lambda z: -ZONE_PRIORITY.index(z.type)):
        cv2.fillPoly(overlay, [zone.contour.astype(np.int32)], ZONE_COLORS[zone.type])
    cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0, dst=out)

    for zone in zone_map.zones:
        pts = zone.contour.astype(np.int32)
        cv2.polylines(out, [pts], isClosed=True, color=ZONE_COLORS[zone.type], thickness=2)
        if labels:
            _put_text(out, zone.name, _label_spot(zone, zone_map), ZONE_COLORS[zone.type], center=True)

    for line in zone_map.lines.values():
        p1 = (int(round(line.p1[0])), int(round(line.p1[1])))
        p2 = (int(round(line.p2[0])), int(round(line.p2[1])))
        cv2.line(out, p1, p2, LINE_COLOR, 2)
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        tip = (int(mid[0] + line.normal[0] * 30), int(mid[1] + line.normal[1] * 30))
        cv2.arrowedLine(out, mid, tip, LINE_COLOR, 2, tipLength=0.4)
        if labels:
            beyond = (int(mid[0] + line.normal[0] * 55), int(mid[1] + line.normal[1] * 55))
            _put_text(out, f"{line.name} +", beyond, LINE_COLOR, center=True)
    return out


def _label_spot(zone: Zone, zone_map: ZoneMap) -> tuple[int, int]:
    """구역 이름을 적을 자리. 다른 구역에 덮이지 않고 가장 안쪽인 곳을 골라요.

    후보는 다각형의 가운데와, 가운데에서 각 꼭짓점 쪽으로 반쯤 간 점들이에요.
    (차도 한가운데에 횡단보도가 겹쳐 있으면 가운데에 적은 이름이 서로 겹치기 때문이에요.)
    """
    pts = zone.contour.reshape(-1, 2)
    center = pts.mean(axis=0)
    candidates = [center] + [(center + p) / 2 for p in pts]
    best, best_dist = center, -math.inf
    for cand in candidates:
        point = (float(cand[0]), float(cand[1]))
        if zone_map.classify(point, 0)[1] != zone.name:
            continue
        dist = zone.signed_distance(point)
        if dist > best_dist:
            best, best_dist = cand, dist
    return int(best[0]), int(best[1])


def draw_grid(image: np.ndarray, step: int = 100) -> np.ndarray:
    """좌표를 읽기 쉽게 눈금선과 숫자를 그린 새 이미지를 돌려줘요. 구역 좌표를 정할 때 써요."""
    out = image.copy()
    height, width = out.shape[:2]
    color = (255, 255, 255)
    for x in range(step, width, step):
        cv2.line(out, (x, 0), (x, height - 1), color, 1)
        _put_text(out, str(x), (x + 2, 14), color, scale=0.4)
    for y in range(step, height, step):
        cv2.line(out, (0, y), (width - 1, y), color, 1)
        _put_text(out, str(y), (2, y - 3), color, scale=0.4)
    return out


def _put_text(image: np.ndarray, text: str, org: tuple[int, int], color, scale: float = 0.5,
              center: bool = False) -> None:
    """검은 바탕 상자 위에 쓴 글자. 밝은 배경에서도 읽히게 하려는 거예요. (한글은 그려지지 않아요)

    center=True면 org가 글자의 가운데가 되게 그려요.

    확인한 버전: opencv-python 5.0.0 — 굵기를 바꾸면 글자 폭도 달라져서, 굵은 검은 글자 위에
    얇은 색 글자를 겹치는 "테두리" 방식은 어긋나 보여요. 그래서 바탕 상자를 써요.
    """
    (w, h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    if center:
        org = (org[0] - w // 2, org[1] + h // 2)
    cv2.rectangle(image, (org[0] - 2, org[1] - h - 2), (org[0] + w + 2, org[1] + baseline + 1), (0, 0, 0), -1)
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


# ---------- 구역 파일 해석 (잘못 그린 파일은 여기서 바로 알려 줘요) ----------

def _parse_zone(raw: dict) -> Zone:
    name = raw["name"]
    if raw["type"] not in ZONE_PRIORITY:
        raise ValueError(f"구역 '{name}': type은 {ZONE_PRIORITY} 중 하나여야 해요 (받은 값: {raw['type']!r})")
    points = np.asarray(raw["polygon"], dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError(f"구역 '{name}': polygon은 [x, y] 점이 3개 이상이어야 해요")
    return Zone(name=name, type=raw["type"], contour=points.reshape(-1, 1, 2))


def _parse_line(raw: dict) -> Line:
    name = raw["name"]
    p1 = (float(raw["p1"][0]), float(raw["p1"][1]))
    p2 = (float(raw["p2"][0]), float(raw["p2"][1]))
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length == 0:
        raise ValueError(f"기준선 '{name}': p1과 p2가 같은 점이에요")
    positive = raw["positive"]
    if positive not in _DIRECTIONS:
        raise ValueError(f"기준선 '{name}': positive는 {tuple(_DIRECTIONS)} 중 하나여야 해요 (받은 값: {positive!r})")
    # 선에 수직인 벡터는 두 개(서로 반대 방향)예요. 그중 positive 방향과 같은 쪽을 골라요.
    nx, ny = -dy / length, dx / length
    toward = nx * _DIRECTIONS[positive][0] + ny * _DIRECTIONS[positive][1]
    if abs(toward) < 1e-9:
        raise ValueError(f"기준선 '{name}': 선이 positive 방향({positive})과 나란해서 어느 쪽이 +인지 정할 수 없어요")
    if toward < 0:
        nx, ny = -nx, -ny
    return Line(name=name, p1=p1, p2=p2, positive=positive, normal=(nx, ny))


def _check_unique(names: list[str], what: str) -> None:
    seen = set()
    for name in names:
        if name in seen:
            raise ValueError(f"{what}에 같은 이름이 두 번 나와요: '{name}'")
        seen.add(name)
