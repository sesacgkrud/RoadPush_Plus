"""이벤트 결과 모으기와 저장: 추적 로그 → events.csv, counts.csv (형식: docs/02 4.4절).

오프라인 방식(GPU 불필요)의 연결 부분이에요:

    추적 로그 CSV ─▶ tracklog.iter_frames ─▶ EventEngine.update ─▶ EventLog ─▶ CSV

EventLog는 온라인 파이프라인(M3)에서도 그대로 써요. 엔진이 프레임마다 돌려주는
"변화"(확정·종료·통과)를 받아서 이벤트마다 한 줄로 정리해 주는 역할이에요.
"""

from __future__ import annotations

import csv
import json
import platform
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from rp_plus.bench.env import REPO, git_state
from rp_plus.config import load_event_params
from rp_plus.events import EventEngine
from rp_plus.evidence import make_evidence
from rp_plus.tracklog import iter_frames
from rp_plus.zones import ZoneMap

EVENT_COLUMNS = ("event_id", "stream_id", "type", "track_id", "cls_name",
                 "start_ts", "confirm_ts", "end_ts", "end_reason",
                 "zone_from", "zone_to", "linked_event_id",
                 "confirm_frame_idx", "evidence", "params_id")
COUNT_COLUMNS = ("line", "direction", "track_id", "ts")


class EventLog:
    """엔진이 돌려주는 변화를 모아, 이벤트마다 한 줄로 정리해요."""

    def __init__(self):
        self._events: dict[str, dict] = {}     # event_id → 최신 내용 (확정 순서 유지)
        self.counts: list[dict] = []

    def add(self, changes: list[dict]) -> None:
        for change in changes:
            row = {k: v for k, v in change.items() if k != "change"}
            if change["change"] == "counted":
                self.counts.append(row)
            else:
                # 같은 이벤트가 확정 때 한 번, 종료 때 한 번 와요. 나중 것이 end_ts까지 채워진 최신이에요.
                self._events[row["event_id"]] = row

    @property
    def events(self) -> list[dict]:
        return list(self._events.values())


def write_events_csv(path, events: list[dict]) -> None:
    _write_csv(path, EVENT_COLUMNS, events)


def write_counts_csv(path, counts: list[dict]) -> None:
    _write_csv(path, COUNT_COLUMNS, counts)


def run_events(stream_id: str, tracklog_dir, zones_path, params_path, out_dir,
               video_path=None, evidence_dir=None, evidence_config=None) -> dict:
    """Stream 하나의 추적 로그를 이벤트 엔진에 넣고 결과 파일 세 개를 만들어요.

    만드는 파일 (out_dir 아래):
    - <stream_id>.csv         이벤트 (E1, E2, E1E2)
    - <stream_id>.counts.csv  통행량 (C1)
    - <stream_id>.meta.json   실행 조건 (규칙 값, git commit, 라이브러리 버전)

    video_path, evidence_dir, evidence_config를 모두 주면 이벤트마다 흐림 처리한 증거 이미지도
    만들어 evidence 열에 경로를 적어요 (영상이 있어야 해요).

    실행 조건 요약(dict)을 돌려줘요.
    """
    tracklog_dir, out_dir = Path(tracklog_dir), Path(out_dir)
    tracklog_path = tracklog_dir / f"{stream_id}.csv"
    frames_path = tracklog_dir / f"{stream_id}.frames.csv"

    params = load_event_params(params_path)
    zone_map = ZoneMap.load(zones_path)
    engine = EventEngine(stream_id, zone_map, params)
    log = EventLog()

    n_frames = 0
    first_ts = last_ts = None
    for frame_idx, media_ts, dets in iter_frames(tracklog_path, frames_path, stream_id=stream_id):
        log.add(engine.update(frame_idx, media_ts, dets))
        n_frames += 1
        first_ts = media_ts if first_ts is None else first_ts
        last_ts = media_ts
    if last_ts is not None:
        log.add(engine.finish(last_ts))

    events = log.events
    n_evidence = None
    if video_path is not None and evidence_dir is not None and evidence_config is not None:
        with Path(evidence_config).open(encoding="utf-8") as f:
            evidence_cfg = yaml.safe_load(f)
        n_evidence = make_evidence(events, video_path, tracklog_path, frames_path, zone_map,
                                   evidence_dir, evidence_cfg, repo=REPO)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_events_csv(out_dir / f"{stream_id}.csv", events)
    write_counts_csv(out_dir / f"{stream_id}.counts.csv", log.counts)

    commit, dirty = git_state()
    meta = {
        "n_evidence": n_evidence,
        "evidence_config": None if n_evidence is None else str(evidence_config),
        "stream_id": stream_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tracklog_file": str(tracklog_path),
        "frames_file": str(frames_path),
        "zones_file": str(zones_path),
        "params_file": str(params_path),
        "params_id": engine.params_id,
        "params": params,
        "n_frames": n_frames,
        "first_ts": first_ts,
        "last_ts": last_ts,
        "n_events": dict(Counter(e["type"] for e in events)),
        "n_counts": len(log.counts),
        "git_commit": commit,
        "git_dirty": dirty,
        "gpu": None,     # 이벤트 판정은 GPU를 쓰지 않아요
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
        },
    }
    with (out_dir / f"{stream_id}.meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


# ---------- 내부 도구 ----------

def _write_csv(path, columns, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_cell(row.get(col)) for col in columns])


def _cell(value) -> str:
    """CSV 한 칸: 없는 값은 빈칸, 시각 같은 실수는 소수 셋째 자리(ms)까지."""
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)
