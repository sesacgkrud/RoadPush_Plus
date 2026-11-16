"""결과 영상을 만들어요: 구역·박스·이벤트를 그리고 흐림 처리 (GPU 불필요).

    python scripts/render_video.py --stream S01
    python scripts/render_video.py --stream S01 --start 30 --end 40    # 일부 구간만

입력  영상(streams.yaml의 경로), data/tracklogs/S01.csv·S01.frames.csv,
      configs/zones/S01.json, results/events/S01.csv·S01.counts.csv
출력  data/renders/S01.mp4   (*.mp4는 커밋되지 않아요)

공개하기 전에 얼굴·번호판이 가려졌는지 반드시 눈으로 확인하세요.
"""

import argparse
from pathlib import Path

import yaml

from rp_plus.config import load_streams
from rp_plus.render import render_video

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="추적 로그 + 이벤트 → 결과 영상")
    parser.add_argument("--stream", required=True, help="Stream ID (예: S01)")
    parser.add_argument("--start", type=float, default=None, help="시작 시각(초)")
    parser.add_argument("--end", type=float, default=None, help="끝 시각(초)")
    parser.add_argument("--video", default=None, type=Path, help="영상 파일 (기본: streams.yaml의 경로)")
    parser.add_argument("--streams-config", default=REPO / "configs" / "streams.yaml", type=Path)
    parser.add_argument("--tracklog-dir", default=REPO / "data" / "tracklogs", type=Path)
    parser.add_argument("--zones", default=None, type=Path)
    parser.add_argument("--events-dir", default=REPO / "results" / "events", type=Path)
    parser.add_argument("--config", default=REPO / "configs" / "evidence.yaml", type=Path, help="흐림 설정")
    parser.add_argument("--out", default=None, type=Path)
    args = parser.parse_args()

    video = args.video or REPO / load_streams(args.streams_config).get(args.stream).path
    zones = args.zones or REPO / "configs" / "zones" / f"{args.stream}.json"
    out = args.out or REPO / "data" / "renders" / f"{args.stream}.mp4"
    clip = None
    if args.start is not None or args.end is not None:
        clip = (args.start or 0.0, args.end if args.end is not None else float("inf"))
    with args.config.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    meta = render_video(args.stream, video, args.tracklog_dir, zones, args.events_dir, out, cfg, clip=clip)
    print(f"[{args.stream}] {meta['first_ts']:.1f}~{meta['last_ts']:.1f}초, "
          f"프레임 {meta['n_frames']}장, {meta['fps']:.1f} fps → {meta['out_path']}")
    if meta["n_frames"] != meta["n_frames_expected"]:
        print(f"  주의: 추적 로그에는 {meta['n_frames_expected']}장인데 영상에서 {meta['n_frames']}장만 읽었어요")
    print("공개하기 전에 얼굴·번호판이 가려졌는지 눈으로 확인하세요.")


if __name__ == "__main__":
    main()
