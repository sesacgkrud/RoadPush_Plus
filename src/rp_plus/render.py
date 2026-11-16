"""결과 영상 만들기: 원본 영상 위에 구역·박스·이벤트를 그리고 흐림 처리해 저장해요 (M4-9).

    영상 + 추적 로그 + 구역 파일 + 이벤트 CSV ─▶ 분석 프레임마다 그림 ─▶ mp4

이미 만들어 둔 추적 로그와 이벤트 결과를 다시 그리는 것이라 GPU가 필요 없어요.
모든 프레임에 얼굴·번호판 부근 흐림을 적용해요 (evidence.py와 같은 규칙).
흐림은 탐지된 박스에만 적용되니, 공개하기 전에는 반드시 눈으로 확인해요.

.gitignore가 *.mp4 를 막고 있어서 결과 영상은 커밋되지 않아요. 기본 저장 위치는 data/renders/ 예요.
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from rp_plus.events import Detection
from rp_plus.evidence import blur_detections
from rp_plus.tracklog import iter_frames
from rp_plus.video import iter_frames_at
from rp_plus.zones import ZoneMap, _put_text, draw_zones

# 이벤트 종류별 박스 색 (파랑·초록·빨강 순서)
EVENT_COLORS = {
    "E1": (0, 0, 255),        # 빨강: 차도로 나간 보행자
    "E2": (0, 140, 255),      # 주황: 보도를 점유한 차량
    "E1E2": (255, 0, 255),    # 자홍: 점유 때문에 차도로 나간 것으로 의심되는 보행자
}
PLAIN_COLOR = (200, 200, 200)


def load_events_csv(path) -> list[dict]:
    """events.csv를 읽어 시각 열을 숫자로 바꿔요 (빈 end_ts는 None)."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["track_id"] = int(row["track_id"])
        row["confirm_ts"] = float(row["confirm_ts"])
        row["end_ts"] = float(row["end_ts"]) if row.get("end_ts") else None
    return rows


def active_events_at(events: list[dict], ts: float) -> dict[int, str]:
    """시각 ts에 진행 중인 이벤트를 {track_id: 이벤트 종류}로 돌려줘요.

    "진행 중" = 확정된 뒤부터 끝나기 전까지. E1E2는 끝 시각이 없는 연결 기록이라,
    같은 사람·같은 확정 시각의 E1이 진행 중인 동안 그 사람을 E1E2로 표시해요.
    """
    active: dict[int, str] = {}
    linked = {(e["track_id"], e["confirm_ts"]) for e in events if e["type"] == "E1E2"}
    for event in events:
        if event["type"] == "E1E2":
            continue
        if event["confirm_ts"] <= ts + 1e-9 and (event["end_ts"] is None or ts <= event["end_ts"] + 1e-9):
            is_linked = event["type"] == "E1" and (event["track_id"], event["confirm_ts"]) in linked
            active[event["track_id"]] = "E1E2" if is_linked else event["type"]
    return active


def render_frame(frame: np.ndarray, zone_map: ZoneMap, dets: list[Detection], active: dict[int, str],
                 caption: str, cfg: dict) -> np.ndarray:
    """결과 영상의 한 장: 흐림 → 구역 → 박스(진행 중인 이벤트는 색으로) → 설명 글자."""
    out = blur_detections(frame, dets, cfg)
    out = draw_zones(out, zone_map, alpha=cfg["zone_alpha"], labels=False)
    for det in dets:
        event_type = active.get(det.track_id)
        color = EVENT_COLORS.get(event_type, PLAIN_COLOR)
        x1, y1, x2, y2 = (int(round(v)) for v in det.xyxy)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2 if event_type else 1)
        if event_type:
            _put_text(out, f"{event_type} #{det.track_id}", (x1, max(12, y1 - 6)), color)
    _put_text(out, caption, (8, 20), (255, 255, 255), scale=0.6)
    return out


def render_video(stream_id: str, video_path, tracklog_dir, zones_path, events_dir, out_path, cfg: dict,
                 clip: tuple[float, float] | None = None, fps: float | None = None) -> dict:
    """Stream 하나의 결과 영상을 만들어요. 만든 영상의 정보(dict)를 돌려줘요.

    clip = (시작 초, 끝 초)를 주면 그 구간만 그려요.
    fps를 안 주면 분석 프레임 간격에 맞춰서, 재생 속도가 실제 시간과 같게 해요.
    """
    tracklog_dir, events_dir, out_path = Path(tracklog_dir), Path(events_dir), Path(out_path)
    zone_map = ZoneMap.load(zones_path)
    events = load_events_csv(events_dir / f"{stream_id}.csv")
    counts_path = events_dir / f"{stream_id}.counts.csv"
    count_times = []
    if counts_path.is_file():
        with counts_path.open(newline="", encoding="utf-8") as f:
            count_times = sorted(float(r["ts"]) for r in csv.DictReader(f))

    frames = [(idx, ts, dets) for idx, ts, dets in
              iter_frames(tracklog_dir / f"{stream_id}.csv", tracklog_dir / f"{stream_id}.frames.csv",
                          stream_id=stream_id)
              if clip is None or clip[0] <= ts < clip[1]]
    if not frames:
        raise ValueError("그릴 프레임이 없어요 (clip이 추적 로그의 구간과 겹치는지 확인하세요)")
    if fps is None:
        gaps = np.diff([ts for _idx, ts, _dets in frames])
        fps = float(1.0 / np.median(gaps)) if len(gaps) and np.median(gaps) > 0 else 10.0

    by_idx = {idx: (ts, dets) for idx, ts, dets in frames}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    n_written = 0
    try:
        for idx, image in iter_frames_at(video_path, by_idx):
            ts, dets = by_idx[idx]
            done = {t: sum(1 for e in events if e["type"] == t and e["confirm_ts"] <= ts + 1e-9)
                    for t in ("E1", "E2")}
            n_counts = sum(1 for t in count_times if t <= ts + 1e-9)
            caption = f"{stream_id}  t={ts:.1f}s  E1:{done['E1']}  E2:{done['E2']}  C1:{n_counts}"
            rendered = render_frame(image, zone_map, dets, active_events_at(events, ts), caption, cfg)
            if writer is None:
                height, width = rendered.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                if not writer.isOpened():
                    raise OSError(f"결과 영상을 만들 수 없어요: {out_path}")
            writer.write(rendered)
            n_written += 1
    finally:
        if writer is not None:
            writer.release()
    return {"stream_id": stream_id, "out_path": str(out_path), "n_frames": n_written,
            "n_frames_expected": len(frames), "fps": fps, "first_ts": frames[0][1], "last_ts": frames[-1][1]}
