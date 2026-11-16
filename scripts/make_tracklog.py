"""영상을 탐지·추적해서 추적 로그를 만들어요 (GPU 사용).

    python scripts/make_tracklog.py --stream S01

기본 경로:
    입력  configs/streams.yaml (영상 경로·사용 구간), configs/tracklog.yaml (탐지·추적 설정)
    출력  data/tracklogs/S01.csv, S01.frames.csv, S01.meta.json, data/frames/S01.jpg
"""

import argparse
from pathlib import Path

import yaml

from rp_plus.config import load_streams
from rp_plus.offline_track import run_tracklog

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="영상 → 추적 로그 CSV")
    parser.add_argument("--stream", required=True, help="Stream ID (예: S01)")
    parser.add_argument("--streams-config", default=REPO / "configs" / "streams.yaml", type=Path)
    parser.add_argument("--config", default=REPO / "configs" / "tracklog.yaml", type=Path)
    parser.add_argument("--out-dir", default=REPO / "data" / "tracklogs", type=Path)
    parser.add_argument("--frames-dir", default=REPO / "data" / "frames", type=Path)
    args = parser.parse_args()

    streams = load_streams(args.streams_config)
    spec = streams.get(args.stream)
    with args.config.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    meta = run_tracklog(spec, streams.analysis_fps, cfg, REPO, args.out_dir, args.frames_dir,
                        config_name=str(args.config))

    video = meta["video"]
    print(f"[{spec.id}] {video['width']}x{video['height']} {video['fps']:.2f}fps, "
          f"stride {meta['stride']} → 실제 분석 {meta['analysis_fps_actual']:.2f} FPS")
    if spec.source_fps is not None and abs(spec.source_fps - video["fps"]) > 0.01:
        print(f"  주의: streams.yaml의 source_fps({spec.source_fps})가 실제 영상({video['fps']:.2f})과 달라요")
    print(f"  프레임 {meta['n_frames']}장, 추적 줄 {meta['n_rows']}개, ID {meta['n_tracks']}개")
    print(f"결과: {args.out_dir}/{spec.id}.csv, .frames.csv, .meta.json / {args.frames_dir}/{spec.id}.jpg")


if __name__ == "__main__":
    main()
