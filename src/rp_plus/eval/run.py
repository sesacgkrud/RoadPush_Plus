"""품질 평가 실행: 이벤트 CSV + 정답 목록 → 점수표 파일 (docs/06 4절).

    results/events/S0x.csv, S0x.counts.csv  +  labels/gt/S0x.csv
        └─▶ results/events/<split>_summary.csv   Stream·type별 TP/FP/FN, 정밀도·재현율 + 합계
            results/events/<split>_matches.csv   사건별 판정 (실패 사례 분석의 출발점)
            results/events/<split>_c1.csv        통행량 구간별 개수 비교
            results/events/<split>_meta.json     실행 조건

split은 "tune"(조정 구간) 또는 "eval"(평가 구간)이에요.
평가 구간 점수는 마지막에 한 번만 계산하는 것이 원칙이라, eval 결과가 이미 있으면 덮어쓰지 않고 멈춰요.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import yaml

from rp_plus.bench.env import git_state
from rp_plus.config import load_streams
from rp_plus.eval.gt import load_gt
from rp_plus.eval.score import C1_COLUMNS, MATCH_COLUMNS, SUMMARY_COLUMNS, add_totals, evaluate_stream

SPLITS = ("tune", "eval")


def run_evaluation(repo, split: str, events_dir=None, gt_dir=None, overwrite: bool = False) -> dict:
    """정답 목록이 있는 모든 Stream을 채점해 파일로 저장하고, 요약(dict)을 돌려줘요."""
    if split not in SPLITS:
        raise ValueError(f"split은 {SPLITS} 중 하나여야 해요 (받은 값: {split!r})")
    repo = Path(repo)
    events_dir = Path(events_dir) if events_dir else repo / "results" / "events"
    gt_dir = Path(gt_dir) if gt_dir else repo / "labels" / "gt"
    summary_path = events_dir / f"{split}_summary.csv"
    if split == "eval" and summary_path.exists() and not overwrite:
        raise FileExistsError(
            f"{summary_path}가 이미 있어요. 평가 구간 점수는 한 번만 계산하는 것이 원칙이에요 (docs/06 1절). "
            "정말 다시 계산해야 하면 overwrite를 켜고, 그 사이 규칙 값을 바꿨다면 바꿨다고 기록하세요")

    with (repo / "configs" / "eval.yaml").open(encoding="utf-8") as f:
        tolerance = float(yaml.safe_load(f)["match_tolerance_sec"])
    streams = load_streams(repo / "configs" / "streams.yaml").streams

    summaries, matches, c1_rows = [], [], []
    evaluated, skipped, params_ids = [], {}, set()
    for stream_id, spec in streams.items():
        gt_path = gt_dir / f"{stream_id}.csv"
        events_path = events_dir / f"{stream_id}.csv"
        if not gt_path.is_file():
            skipped[stream_id] = "정답 목록 없음"
            continue
        if not events_path.is_file():
            skipped[stream_id] = "이벤트 결과 없음"
            continue
        events = _read_csv(events_path)
        counts_path = events_dir / f"{stream_id}.counts.csv"
        counts = _read_csv(counts_path) if counts_path.is_file() else []
        params_ids.update(e["params_id"] for e in events if e.get("params_id"))
        s, m, c = evaluate_stream(spec, events, counts, load_gt(gt_path, stream_id=stream_id), split, tolerance)
        summaries += s
        matches += m
        c1_rows += c
        evaluated.append(stream_id)

    summaries = add_totals(summaries)
    events_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(summary_path, SUMMARY_COLUMNS, summaries)
    _write_csv(events_dir / f"{split}_matches.csv", MATCH_COLUMNS, matches)
    _write_csv(events_dir / f"{split}_c1.csv", C1_COLUMNS, c1_rows)

    commit, dirty = git_state()
    meta = {
        "split": split,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tolerance_sec": tolerance,
        "streams_evaluated": evaluated,
        "streams_skipped": skipped,
        "params_ids": sorted(params_ids),       # 이벤트를 만들 때 쓴 규칙 값의 지문
        "git_commit": commit,
        "git_dirty": dirty,
    }
    with (events_dir / f"{split}_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return dict(meta, summary=summaries, c1=c1_rows)


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, columns, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(["" if row.get(c) is None else
                             (f"{row[c]:.3f}" if isinstance(row[c], float) else row[c]) for c in columns])
