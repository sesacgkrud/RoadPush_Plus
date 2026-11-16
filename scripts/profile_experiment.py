"""torch.profiler로 실험 설정의 탐지·추적 부분을 기록해요 (GPU 사용).

    python scripts/profile_experiment.py --config configs/experiments/B0.yaml
    python scripts/profile_experiment.py --config configs/experiments/X1.yaml
    python scripts/profile_experiment.py --compare B0 X1      # 두 표를 프레임당 시간으로 비교

출력  results/bench/profiler_<run_id>.csv, profiler_<a>_vs_<b>.csv
"""

import argparse
from pathlib import Path

from rp_plus.bench.profiler import TOTAL, compare_profiles, profile_experiment

REPO = Path(__file__).resolve().parents[1]


def num(value) -> str:
    return "–" if value is None else f"{value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Profiler: 연산별 Self CPU / Self CUDA 시간")
    parser.add_argument("--config", type=Path, help="실험 설정 (예: configs/experiments/B0.yaml)")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), help="이미 기록한 두 run_id를 비교")
    parser.add_argument("--batches", type=int, default=20, help="기록할 batch 수")
    parser.add_argument("--warmup", type=int, default=10, help="기록 전에 돌릴 batch 수")
    parser.add_argument("--out-dir", default=REPO / "results" / "bench", type=Path)
    args = parser.parse_args()
    if not args.config and not args.compare:
        parser.error("--config 또는 --compare 중 하나가 필요해요")

    if args.config:
        rows = profile_experiment(args.config, REPO, args.out_dir, n_batches=args.batches,
                                  warmup_batches=args.warmup)
        total = rows[0]
        print(f"[{total['run_id']}] batch {total['n_batches']}개, 프레임 {total['frames']}장")
        print(f"  프레임당 Self CPU {num(total['self_cpu_ms_per_frame'])} ms, "
              f"Self CUDA {num(total['self_cuda_ms_per_frame'])} ms")
        print(f"{'연산':<44}{'횟수':>8}{'CPU ms':>11}{'CUDA ms':>11}")
        for row in rows[1:11]:
            print(f"{row['name'][:43]:<44}{row['calls']:>8}{num(row['self_cpu_ms']):>11}{num(row['self_cuda_ms']):>11}")
        print(f"저장: {args.out_dir}/profiler_{total['run_id']}.csv")

    if args.compare:
        a, b = args.compare
        rows = compare_profiles(args.out_dir, a, b)
        print(f"프레임당 시간(ms) 비교: {a} vs {b}")
        print(f"{'연산':<40}{'CPU ' + a:>12}{'CPU ' + b:>12}{'CUDA ' + a:>12}{'CUDA ' + b:>12}")
        for row in rows:
            name = "합계" if row["name"] == TOTAL else row["name"][:39]
            print(f"{name:<40}{num(row['a_self_cpu_ms_per_frame']):>12}{num(row['b_self_cpu_ms_per_frame']):>12}"
                  f"{num(row['a_self_cuda_ms_per_frame']):>12}{num(row['b_self_cuda_ms_per_frame']):>12}")
        print(f"저장: {args.out_dir}/profiler_{a}_vs_{b}.csv")


if __name__ == "__main__":
    main()
