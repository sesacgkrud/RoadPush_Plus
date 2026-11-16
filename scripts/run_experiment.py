"""성능 실험을 실행해요 (GPU 사용).

    python scripts/run_experiment.py --config configs/experiments/B0.yaml

실행 전에 docs/03 2절 체크리스트(전원 어댑터, Extreme Performance, 최고 성능, GPU 쓰는 앱 종료)를
확인하세요. 결과는 results/bench/<run_id>.csv 등에 저장돼요.
"""

import argparse
from pathlib import Path

from rp_plus.experiment import run_experiment

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="실험 설정 파일 → 반복 실행 → 결과 CSV")
    parser.add_argument("--config", required=True, type=Path, help="실험 설정 (예: configs/experiments/B0.yaml)")
    parser.add_argument("--out-dir", default=None, type=Path, help="결과 폴더 (기본: results/bench)")
    parser.add_argument("--overwrite", action="store_true", help="같은 run_id의 결과가 있어도 덮어써요")
    args = parser.parse_args()

    run_experiment(args.config, REPO, out_dir=args.out_dir, overwrite=args.overwrite)
    print(f"결과: {args.out_dir or REPO / 'results' / 'bench'}")


if __name__ == "__main__":
    main()
