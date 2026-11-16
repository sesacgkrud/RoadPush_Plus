"""대시보드가 보여 줄 내용을 저장된 결과 파일에서 읽어요 (M5-5).

대시보드는 아무것도 계산하거나 측정하지 않아요. results/ 와 data/renders/ 에 이미 있는
파일만 읽어서 보여 줘요. 파일이 없으면 None이나 빈 목록을 돌려주고, 화면에는 "측정 전"으로 나와요.

화면 코드(app/dashboard.py)와 나눠 둔 이유: 읽는 부분만 따로 테스트하기 위해서예요.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

EVENT_TYPES = ("E1", "E2", "E1E2")
_NOT_STREAMS = ("eval_", "tune_")        # results/events 안의 평가 결과 파일은 Stream이 아니에요


def read_csv(path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def list_streams(repo) -> list[str]:
    """이벤트 결과가 있는 Stream ID 목록."""
    events_dir = Path(repo) / "results" / "events"
    if not events_dir.is_dir():
        return []
    return sorted(p.stem for p in events_dir.glob("*.csv")
                  if "." not in p.stem and not p.stem.startswith(_NOT_STREAMS))


def load_stream(repo, stream_id: str) -> dict:
    """Stream 하나의 이벤트·통행량·실행 조건·결과 영상 경로."""
    repo = Path(repo)
    events_dir = repo / "results" / "events"
    events = read_csv(events_dir / f"{stream_id}.csv")
    counts = read_csv(events_dir / f"{stream_id}.counts.csv")
    meta_path = events_dir / f"{stream_id}.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else None
    video = repo / "data" / "renders" / f"{stream_id}.mp4"
    tiles = {t: sum(1 for e in events if e["type"] == t) for t in EVENT_TYPES}
    tiles["C1"] = len(counts)
    return {"stream_id": stream_id, "events": events, "counts": counts, "meta": meta, "tiles": tiles,
            "video": video if video.is_file() else None}


def evidence_image(repo, event: dict) -> Path | None:
    """이벤트의 증거 이미지 경로. 없거나 blur_ 로 시작하지 않으면 None (흐림 처리한 것만 보여 줘요)."""
    text = event.get("evidence") or ""
    if not text:
        return None
    path = Path(text)
    if not path.is_absolute():
        path = Path(repo) / path
    return path if path.is_file() and path.name.startswith("blur_") else None


def load_bench(repo) -> dict:
    """성능 실험 요약표와 그림 파일 목록."""
    repo = Path(repo)
    figures_dir = repo / "results" / "figures"
    return {"summary": read_csv(repo / "results" / "bench" / "summary.csv"),
            "figures": sorted(figures_dir.glob("*.png")) if figures_dir.is_dir() else []}


def load_eval(repo) -> dict:
    """평가 구간 점수표 (scripts/evaluate.py --split eval 의 결과)."""
    events_dir = Path(repo) / "results" / "events"
    meta_path = events_dir / "eval_meta.json"
    return {"summary": read_csv(events_dir / "eval_summary.csv"),
            "c1": read_csv(events_dir / "eval_c1.csv"),
            "meta": json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else None}


def percent(text) -> str:
    """0~1 비율을 "66.7%"로. 값이 없으면 "–"."""
    return "–" if text in (None, "") else f"{float(text) * 100:.1f}%"
