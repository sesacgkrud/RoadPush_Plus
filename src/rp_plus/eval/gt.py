"""정답 목록 읽기 (labels/gt/S01.csv, 형식: docs/06 2절).

열: stream_id, type, ts, end_ts, direction, note

type별 뜻:
- E1         ts = 사람이 차도로 내려선 시각
- E2         ts = 차량이 보도에 멈춘 시각. end_ts(선택) = 떠난 시각
- C1         ts = 기준선을 지난 시각, direction = + 또는 -
- C1_WINDOW  통행량을 센 구간. ts = 시작, end_ts = 끝.
             C1은 영상 전체가 아니라 정해 둔 구간에서만 세기 때문에(docs/06 2절 4번),
             "어느 구간을 셌는지"를 알아야 엔진의 개수와 비교할 수 있어요.

note에 "애매"가 들어 있으면 평가에서 빼요: 놓쳐도 누락으로 세지 않고,
엔진이 잡아도 맞음·오탐 어느 쪽으로도 세지 않아요.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

GT_COLUMNS = ("stream_id", "type", "ts", "end_ts", "direction", "note")
GT_TYPES = ("E1", "E2", "C1", "C1_WINDOW")
AMBIGUOUS_MARK = "애매"


@dataclass(frozen=True)
class GtEvent:
    stream_id: str
    type: str
    ts: float
    end_ts: float | None = None
    direction: str | None = None      # C1만: "+" 또는 "-"
    note: str = ""

    @property
    def ambiguous(self) -> bool:
        return AMBIGUOUS_MARK in self.note


def load_gt(path, stream_id: str | None = None) -> list[GtEvent]:
    """정답 목록 CSV를 읽어요. 잘못 적힌 줄은 줄 번호와 함께 바로 알려 줘요."""
    path = Path(path)
    out: list[GtEvent] = []
    with path.open(newline="", encoding="utf-8-sig") as f:      # 엑셀이 붙이는 BOM도 받아 줘요
        reader = csv.DictReader(f)
        missing = [c for c in ("stream_id", "type", "ts") if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: 열이 빠졌어요: {', '.join(missing)}")
        for line_no, row in enumerate(reader, start=2):
            where = f"{path} {line_no}번째 줄"
            sid = (row.get("stream_id") or "").strip()
            type_ = (row.get("type") or "").strip()
            if not sid and not type_:
                continue                                         # 빈 줄
            if stream_id is not None and sid != stream_id:
                raise ValueError(f"{where}: stream_id가 {stream_id}가 아니에요 ({sid})")
            if type_ not in GT_TYPES:
                raise ValueError(f"{where}: type은 {', '.join(GT_TYPES)} 중 하나여야 해요 (받은 값: {type_!r})")
            ts = _number(row.get("ts"), where, "ts")
            if ts is None:
                raise ValueError(f"{where}: ts가 비었어요")
            end_ts = _number(row.get("end_ts"), where, "end_ts")
            direction = (row.get("direction") or "").strip().replace("−", "-") or None   # 유니코드 빼기 기호도 허용
            if type_ == "C1" and direction not in ("+", "-"):
                raise ValueError(f"{where}: C1은 direction이 + 또는 - 여야 해요 (받은 값: {direction!r})")
            if type_ == "C1_WINDOW" and (end_ts is None or end_ts <= ts):
                raise ValueError(f"{where}: C1_WINDOW는 end_ts가 ts보다 커야 해요")
            out.append(GtEvent(sid, type_, ts, end_ts, direction, (row.get("note") or "").strip()))
    return out


def _number(text, where: str, name: str) -> float | None:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{where}: {name}가 숫자가 아니에요 ({text!r})") from None
