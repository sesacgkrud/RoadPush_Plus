"""추적 로그로 이벤트를 판정해요 (GPU 불필요).

    python scripts/run_events.py --stream S01
    python scripts/run_events.py --stream S01 --evidence    # 증거 이미지도 (영상 필요)

기본 경로:
    입력  data/tracklogs/S01.csv, data/tracklogs/S01.frames.csv
          configs/zones/S01.json, configs/events.yaml
    출력  results/events/S01.csv, S01.counts.csv, S01.meta.json
"""

import argparse
from pathlib import Path

from rp_plus.config import load_streams
from rp_plus.eventlog import run_events

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="추적 로그 → 이벤트 CSV")
    parser.add_argument("--stream", required=True, help="Stream ID (예: S01)")
    parser.add_argument("--tracklog-dir", default=REPO / "data" / "tracklogs", type=Path)
    parser.add_argument("--zones", default=None, type=Path, help="구역 파일 (기본: configs/zones/<stream>.json)")
    parser.add_argument("--events-config", default=REPO / "configs" / "events.yaml", type=Path)
    parser.add_argument("--out-dir", default=REPO / "results" / "events", type=Path)
    parser.add_argument("--evidence", action="store_true",
                        help="흐림 처리한 증거 이미지도 만들어요 (영상 파일이 있어야 해요)")
    parser.add_argument("--video", default=None, type=Path, help="영상 파일 (기본: streams.yaml의 경로)")
    parser.add_argument("--streams-config", default=REPO / "configs" / "streams.yaml", type=Path)
    parser.add_argument("--evidence-config", default=REPO / "configs" / "evidence.yaml", type=Path)
    parser.add_argument("--evidence-dir", default=REPO / "results" / "evidence", type=Path)
    args = parser.parse_args()

    zones = args.zones or REPO / "configs" / "zones" / f"{args.stream}.json"
    evidence_args = {}
    if args.evidence:
        video = args.video or REPO / load_streams(args.streams_config).get(args.stream).path
        evidence_args = {"video_path": video, "evidence_dir": args.evidence_dir,
                         "evidence_config": args.evidence_config}
    meta = run_events(args.stream, args.tracklog_dir, zones, args.events_config, args.out_dir, **evidence_args)

    print(f"[{meta['stream_id']}] 프레임 {meta['n_frames']}장 "
          f"({meta['first_ts']}~{meta['last_ts']}초), 규칙 값 {meta['params_id']}")
    for type_, n in sorted(meta["n_events"].items()):
        print(f"  {type_}: {n}건")
    print(f"  C1: {meta['n_counts']}건")
    print(f"결과: {args.out_dir}/{args.stream}.csv, .counts.csv, .meta.json")
    if args.evidence:
        print(f"증거 이미지 {meta['n_evidence']}장: {args.evidence_dir}/blur_*.jpg "
              "(커밋 전에 얼굴·번호판이 가려졌는지 눈으로 확인하세요)")


if __name__ == "__main__":
    main()
