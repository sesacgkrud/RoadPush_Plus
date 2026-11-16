"""추적 로그 읽기/쓰기 (형식: docs/02_아키텍처.md 4.2절).

파일은 Stream마다 두 개예요.
- S01.csv         : 추적 결과. 한 줄 = 한 프레임의 한 대상.
- S01.frames.csv  : 분석한 프레임 목록. 아무것도 안 잡힌 프레임도 들어 있어요.

frames 파일이 따로 있는 이유: 이벤트 엔진은 "안 보인 시간"도 세야 해서(E2 종료, 놓친 ID 정리),
탐지가 없던 프레임도 빠짐없이 엔진에 넣어 줘야 하기 때문이에요.

이 모듈은 GPU·Ultralytics를 쓰지 않아요.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator
from pathlib import Path

from rp_plus.events import Detection

TRACKLOG_COLUMNS = ("stream_id", "frame_idx", "media_ts", "track_id",
                    "cls_id", "cls_name", "conf", "x1", "y1", "x2", "y2")
FRAMES_COLUMNS = ("frame_idx", "media_ts")


# ---------- 쓰기 ----------

def write_tracklog(path, rows: Iterable[dict]) -> None:
    """추적 결과를 CSV로 저장해요. rows의 dict는 TRACKLOG_COLUMNS의 키를 모두 가져야 해요."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(TRACKLOG_COLUMNS)
        for r in rows:
            writer.writerow([
                r["stream_id"], int(r["frame_idx"]), f"{float(r['media_ts']):.3f}", int(r["track_id"]),
                int(r["cls_id"]), r["cls_name"], f"{float(r['conf']):.4f}",
                f"{float(r['x1']):.1f}", f"{float(r['y1']):.1f}", f"{float(r['x2']):.1f}", f"{float(r['y2']):.1f}",
            ])


def write_frames(path, frames: Iterable[tuple[int, float]]) -> None:
    """분석한 프레임 목록 (frame_idx, media_ts)을 CSV로 저장해요."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FRAMES_COLUMNS)
        for frame_idx, media_ts in frames:
            writer.writerow([int(frame_idx), f"{float(media_ts):.3f}"])


# ---------- 읽기 ----------

def read_frames(path) -> list[tuple[int, float]]:
    """분석한 프레임 목록을 [(frame_idx, media_ts), ...]로 읽어요."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        _require_columns(reader.fieldnames, FRAMES_COLUMNS, path)
        return [(int(r["frame_idx"]), float(r["media_ts"])) for r in reader]


def iter_frames(tracklog_path, frames_path, stream_id: str | None = None,
                ) -> Iterator[tuple[int, float, list[Detection]]]:
    """분석한 프레임을 시간 순서대로 하나씩 (frame_idx, media_ts, 탐지 목록)으로 돌려줘요.

    돌려주는 모양이 EventEngine.update()의 인자와 같아서 그대로 넘기면 돼요.
    stream_id를 주면 로그의 stream_id가 같은지도 확인해요.
    """
    frames = read_frames(frames_path)
    for (_prev_idx, prev_ts), (idx, ts) in zip(frames, frames[1:]):
        if ts <= prev_ts:
            raise ValueError(f"{frames_path}: 프레임이 시간 순서가 아니에요 (frame_idx {idx}, media_ts {ts})")
    known = {idx for idx, _ts in frames}

    by_frame: dict[int, list[Detection]] = {}
    with Path(tracklog_path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        _require_columns(reader.fieldnames, TRACKLOG_COLUMNS, tracklog_path)
        for r in reader:
            if stream_id is not None and r["stream_id"] != stream_id:
                raise ValueError(f"{tracklog_path}: stream_id가 {stream_id}가 아닌 줄이 있어요 ({r['stream_id']})")
            idx = int(r["frame_idx"])
            if idx not in known:
                raise ValueError(f"{tracklog_path}: frame_idx {idx}가 프레임 목록({frames_path})에 없어요")
            by_frame.setdefault(idx, []).append(Detection(
                track_id=int(r["track_id"]),
                cls_name=r["cls_name"],
                conf=float(r["conf"]),
                xyxy=(float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])),
            ))

    for idx, ts in frames:
        yield idx, ts, by_frame.get(idx, [])


def _require_columns(found, required, path) -> None:
    missing = [c for c in required if c not in (found or [])]
    if missing:
        raise ValueError(f"{path}: 열이 빠졌어요: {', '.join(missing)}")
