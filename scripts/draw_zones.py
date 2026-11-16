"""구역 파일을 첫 프레임 위에 그려서 미리보기 이미지를 만들어요 (GPU 불필요).

    python scripts/draw_zones.py --stream S01              # 첫 프레임 위에
    python scripts/draw_zones.py --stream S01 --grid 100   # 좌표 눈금도 같이 (구역 좌표를 정할 때)
    python scripts/draw_zones.py --stream S01 --blank      # 배경 없이 구역만

기본 경로:
    입력  configs/zones/S01.json, data/frames/S01.jpg (make_tracklog가 저장한 첫 프레임)
    출력  data/frames/S01.zones.jpg

출력은 흐림 처리 전 이미지라 data/ 아래에 두고 커밋하지 않아요.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from rp_plus.zones import ZoneMap, draw_grid, draw_zones

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="구역 미리보기 이미지")
    parser.add_argument("--stream", required=True, help="Stream ID (예: S01)")
    parser.add_argument("--zones", default=None, type=Path, help="구역 파일 (기본: configs/zones/<stream>.json)")
    parser.add_argument("--image", default=None, type=Path, help="배경 이미지 (기본: data/frames/<stream>.jpg)")
    parser.add_argument("--blank", action="store_true", help="배경 없이 검은 바탕에 그려요")
    parser.add_argument("--grid", default=0, type=int, metavar="PX", help="이 간격(픽셀)으로 좌표 눈금을 그려요")
    parser.add_argument("--out", default=None, type=Path, help="출력 (기본: data/frames/<stream>.zones.jpg)")
    args = parser.parse_args()

    zone_map = ZoneMap.load(args.zones or REPO / "configs" / "zones" / f"{args.stream}.json")
    width, height = zone_map.image_size

    if args.blank:
        if not width or not height:
            sys.exit("구역 파일에 image_size가 없어서 빈 바탕을 만들 수 없어요")
        image = np.zeros((height, width, 3), dtype=np.uint8)
    else:
        image_path = args.image or REPO / "data" / "frames" / f"{args.stream}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            sys.exit(f"배경 이미지를 읽을 수 없어요: {image_path} (먼저 make_tracklog를 실행하거나 --blank를 쓰세요)")
        if (image.shape[1], image.shape[0]) != (width, height):
            sys.exit(f"구역 파일의 image_size({width}x{height})가 이미지 크기"
                     f"({image.shape[1]}x{image.shape[0]})와 달라요. 좌표가 다른 해상도 기준일 수 있어요")

    outside = zone_map.out_of_image()
    if outside:
        print(f"주의: 화면 밖으로 나간 점이 있어요: {', '.join(outside)}")

    if args.grid:
        image = draw_grid(image, args.grid)
    preview = draw_zones(image, zone_map)

    out = args.out or REPO / "data" / "frames" / f"{args.stream}.zones.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), preview)
    print(f"[{args.stream}] 구역 {len(zone_map.zones)}개, 기준선 {len(zone_map.lines)}개 → {out}")


if __name__ == "__main__":
    main()
