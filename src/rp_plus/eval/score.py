"""정답 목록과 엔진 이벤트를 짝지어 정밀도·재현율을 계산해요 (docs/06 3·4절).

용어:
- TP (맞음)   엔진 이벤트와 정답이 짝지어짐
- FP (오탐)   엔진은 잡았는데 짝이 되는 정답이 없음
- FN (누락)   정답은 있는데 엔진이 못 잡음
- 정밀도 = TP / (TP + FP)   "엔진이 잡은 것 중 진짜의 비율"
- 재현율 = TP / (TP + FN)   "진짜 중 엔진이 잡은 비율"

짝짓기 규칙 (docs/06 3절):
- 같은 Stream·같은 type끼리, 엔진의 start_ts와 정답의 ts 차이가 허용 오차 이내.
- 정답 하나에는 엔진 이벤트 하나만. 시각이 가장 가까운 쌍부터 짝지어요.
- "애매"로 표시한 정답은 평가에서 빼요.

평가 구간의 점수는 마지막에 한 번만 계산해요. 그 점수를 보고 규칙 값을 고르면 안 돼요 (docs/06 1절).
"""

from __future__ import annotations

from rp_plus.config import StreamSpec
from rp_plus.eval.gt import GtEvent

EVENT_TYPES = ("E1", "E2")       # 시각으로 짝짓는 이벤트. E1E2는 E1의 연결 기록이라 따로 채점하지 않아요.

SUMMARY_COLUMNS = ("split", "stream_id", "type", "n_gt", "n_engine", "tp", "fp", "fn",
                   "precision", "recall", "f1", "n_gt_ambiguous", "n_engine_ignored", "tolerance_sec")
MATCH_COLUMNS = ("split", "stream_id", "type", "result", "event_id", "event_ts", "gt_ts", "dt_sec", "gt_note")
C1_COLUMNS = ("split", "stream_id", "window_start", "window_end", "direction",
              "n_gt", "n_engine", "abs_error", "ratio")
TOTAL = "합계"


def match_by_time(engine_ts: list[float], gt_ts: list[float], tolerance: float) -> list[tuple[int, int]]:
    """시각이 가까운 것부터 일대일로 짝지어요. (엔진 쪽 번호, 정답 쪽 번호) 목록을 돌려줘요.

    허용 오차 안의 모든 쌍을 시각 차이가 작은 순으로 늘어놓고, 둘 다 아직 짝이 없으면 짝지어요.
    """
    pairs = sorted(
        (abs(e - g), i, j)
        for i, e in enumerate(engine_ts) for j, g in enumerate(gt_ts)
        if abs(e - g) <= tolerance + 1e-9
    )
    used_engine: set[int] = set()
    used_gt: set[int] = set()
    matches = []
    for _dt, i, j in pairs:
        if i in used_engine or j in used_gt:
            continue
        used_engine.add(i)
        used_gt.add(j)
        matches.append((i, j))
    return sorted(matches)


def ratio_or_none(numerator: int, denominator: int) -> float | None:
    """나눌 수 없으면(분모 0) None. 0으로 적으면 "점수가 0"으로 오해하게 돼요."""
    return numerator / denominator if denominator else None


def score_events(stream_id: str, type_: str, events: list[dict], gts: list[GtEvent], tolerance: float,
                 split: str) -> tuple[dict, list[dict]]:
    """Stream 하나·type 하나를 채점해요. (요약 한 줄, 사건별 판정 목록)을 돌려줘요.

    events: 엔진 이벤트 (event_id, start_ts가 있는 dict). gts: 같은 Stream·type의 정답.
    """
    real = [g for g in gts if not g.ambiguous]
    ambiguous = [g for g in gts if g.ambiguous]
    engine_ts = [float(e["start_ts"]) for e in events]

    # 1) 먼저 확실한 정답과 짝지어요.
    matches = match_by_time(engine_ts, [g.ts for g in real], tolerance)
    matched_engine = {i for i, _j in matches}
    matched_gt = {j for _i, j in matches}

    # 2) 짝을 못 찾은 엔진 이벤트가 "애매한 정답" 근처에 있으면 오탐으로 세지 않고 빼요.
    left = [i for i in range(len(events)) if i not in matched_engine]
    ignored = match_by_time([engine_ts[i] for i in left], [g.ts for g in ambiguous], tolerance)
    ignored_engine = {left[i]: ambiguous[j] for i, j in ignored}

    rows = []
    for i, j in matches:
        rows.append(_match_row(split, stream_id, type_, "TP", events[i], real[j]))
    for i, event in enumerate(events):
        if i in matched_engine:
            continue
        if i in ignored_engine:
            rows.append(_match_row(split, stream_id, type_, "ignored", event, ignored_engine[i]))
        else:
            rows.append(_match_row(split, stream_id, type_, "FP", event, None))
    for j, gt in enumerate(real):
        if j not in matched_gt:
            rows.append(_match_row(split, stream_id, type_, "FN", None, gt))

    tp = len(matches)
    fp = len(events) - tp - len(ignored_engine)
    fn = len(real) - tp
    summary = _summary_row(split, stream_id, type_, n_gt=len(real), n_engine=len(events), tp=tp, fp=fp, fn=fn,
                           n_gt_ambiguous=len(ambiguous), n_engine_ignored=len(ignored_engine), tolerance=tolerance)
    return summary, sorted(rows, key=lambda r: (r["event_ts"] if r["event_ts"] is not None else r["gt_ts"]))


def score_c1(stream_id: str, counts: list[dict], gts: list[GtEvent], split: str) -> list[dict]:
    """C1 통행량: 정답을 센 구간(C1_WINDOW)마다 방향별 개수를 비교해요.

    counts: 엔진의 통행량 줄 (direction, ts). 기준선이 여러 개여도 방향별로 합쳐서 세요.
    ratio = 엔진 개수 ÷ 정답 개수 (정답이 0건이면 None).
    """
    rows = []
    for window in sorted((g for g in gts if g.type == "C1_WINDOW"), key=lambda g: g.ts):
        for direction in ("+", "-"):
            n_gt = sum(1 for g in gts if g.type == "C1" and g.direction == direction
                       and window.ts <= g.ts < window.end_ts)
            n_engine = sum(1 for c in counts if c["direction"] == direction
                           and window.ts <= float(c["ts"]) < window.end_ts)
            rows.append({"split": split, "stream_id": stream_id, "window_start": window.ts,
                         "window_end": window.end_ts, "direction": direction, "n_gt": n_gt, "n_engine": n_engine,
                         "abs_error": abs(n_engine - n_gt), "ratio": ratio_or_none(n_engine, n_gt)})
    return rows


def evaluate_stream(spec: StreamSpec, events: list[dict], counts: list[dict], gts: list[GtEvent],
                    split: str, tolerance: float) -> tuple[list[dict], list[dict], list[dict]]:
    """Stream 하나를 한 구간(split: "tune" 또는 "eval")에 대해 채점해요.

    그 구간에 속한 엔진 이벤트(start_ts 기준)와 정답(ts 기준)만 써요.
    (요약 줄들, 사건별 판정, C1 비교)를 돌려줘요.
    """
    gts_in = [g for g in gts if spec.split_of(g.ts) == split]
    summaries, match_rows = [], []
    for type_ in EVENT_TYPES:
        events_in = [e for e in events if e["type"] == type_ and spec.split_of(float(e["start_ts"])) == split]
        summary, rows = score_events(spec.id, type_, events_in, [g for g in gts_in if g.type == type_],
                                     tolerance, split)
        summaries.append(summary)
        match_rows += rows
    counts_in = [c for c in counts if spec.split_of(float(c["ts"])) == split]
    return summaries, match_rows, score_c1(spec.id, counts_in, gts_in, split)


def add_totals(summaries: list[dict]) -> list[dict]:
    """type마다 모든 Stream을 합친 "합계" 줄을 뒤에 붙여요. 비율은 합친 개수로 다시 계산해요."""
    out = list(summaries)
    for type_ in EVENT_TYPES:
        rows = [s for s in summaries if s["type"] == type_]
        if not rows:
            continue
        total = {key: sum(r[key] for r in rows)
                 for key in ("n_gt", "n_engine", "tp", "fp", "fn", "n_gt_ambiguous", "n_engine_ignored")}
        out.append(_summary_row(rows[0]["split"], TOTAL, type_, tolerance=rows[0]["tolerance_sec"], **total))
    return out


# ---------- 내부 도구 ----------

def _summary_row(split, stream_id, type_, *, n_gt, n_engine, tp, fp, fn, n_gt_ambiguous, n_engine_ignored,
                 tolerance) -> dict:
    precision = ratio_or_none(tp, tp + fp)
    recall = ratio_or_none(tp, tp + fn)
    f1 = None
    if precision is not None and recall is not None:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"split": split, "stream_id": stream_id, "type": type_, "n_gt": n_gt, "n_engine": n_engine,
            "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1,
            "n_gt_ambiguous": n_gt_ambiguous, "n_engine_ignored": n_engine_ignored, "tolerance_sec": tolerance}


def _match_row(split, stream_id, type_, result, event: dict | None, gt: GtEvent | None) -> dict:
    event_ts = None if event is None else float(event["start_ts"])
    gt_ts = None if gt is None else gt.ts
    return {"split": split, "stream_id": stream_id, "type": type_, "result": result,
            "event_id": None if event is None else event["event_id"],
            "event_ts": event_ts, "gt_ts": gt_ts,
            "dt_sec": None if event_ts is None or gt_ts is None else event_ts - gt_ts,
            "gt_note": "" if gt is None else gt.note}
