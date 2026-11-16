"""두 실험 실행의 정합성을 비교해요: Stream별 고유 ID 수와 이벤트 수 (docs/05의 X0, GPU 불필요).

    python scripts/run_experiment.py --config configs/experiments/X0_baseline.yaml
    python scripts/run_experiment.py --config configs/experiments/X0_batched.yaml
    python scripts/compare_consistency.py --a X0_baseline --b X0_batched

results/bench/<run_id>.detail.json 두 개를 읽어 표로 보여 주고,
results/bench/consistency_<a>_vs_<b>.csv 로 저장해요.
차이가 크면 속도 비교가 의미 없으니, 측정(B0, X1~)에 들어가기 전에 원인부터 찾아요.
"""

import argparse
from pathlib import Path

from rp_plus.experiment import compare_runs

REPO = Path(__file__).resolve().parents[1]


def cell(value, digits=0) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="두 실행의 ID 수·이벤트 수 비교")
    parser.add_argument("--a", required=True, help="기준 run_id (예: X0_baseline)")
    parser.add_argument("--b", required=True, help="비교할 run_id (예: X0_batched)")
    parser.add_argument("--bench-dir", default=REPO / "results" / "bench", type=Path)
    args = parser.parse_args()

    rows = compare_runs(args.bench_dir, args.a, args.b)

    print(f"{'Stream':<8}{'항목':<12}{args.a:>14}{args.b:>14}{'차이':>8}{'차이(%)':>10}")
    for row in rows:
        print(f"{row['stream_id']:<8}{row['item']:<12}{cell(row['a']):>14}{cell(row['b']):>14}"
              f"{cell(row['diff']):>8}{cell(row['diff_pct'], 1):>10}")

    different = [r for r in rows if r["diff"] != 0]
    if not different:
        print("\n모든 항목이 같아요.")
    else:
        streams = sorted({r["stream_id"] for r in different})
        print(f"\n차이가 있는 항목 {len(different)}개 (Stream: {', '.join(streams)}). "
              "차이가 크면 측정 전에 원인을 확인하세요.")
    print(f"저장: {args.bench_dir}/consistency_{args.a}_vs_{args.b}.csv")


if __name__ == "__main__":
    main()
