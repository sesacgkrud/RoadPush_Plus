"""결과 CSV로 보고용 그림을 그려요 (GPU 불필요).

    python scripts/make_figures.py --throughput B0 X1 X2 --rtf X4_1 X4_2 X4_4 X4_8 --profiler B0 X1

입력  results/bench/summary.csv, profiler_<a>_vs_<b>.csv, (선택) 처리량·재현율 표
출력  results/figures/throughput.png, rtf_by_streams.png, speed_vs_recall.png, profiler_<a>_vs_<b>.png

입력이 없는 그림은 건너뛰고 이유를 알려 줘요. 그림의 숫자는 모두 위 CSV에서 읽어요.
"""

import argparse
from pathlib import Path

from rp_plus.figures import make_figures

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="결과 CSV → 그림")
    parser.add_argument("--throughput", nargs="*", default=[], metavar="RUN", help="처리량 막대에 넣을 run_id (순서대로)")
    parser.add_argument("--rtf", nargs="*", default=[], metavar="RUN", help="Stream 수별 RTF에 넣을 run_id")
    parser.add_argument("--profiler", nargs=2, default=None, metavar=("A", "B"), help="Profiler 비교의 두 run_id")
    parser.add_argument("--recall-csv", default=None, type=Path,
                        help="처리량·재현율 표 (열: label, throughput_fps, recall)")
    parser.add_argument("--bench-dir", default=REPO / "results" / "bench", type=Path)
    parser.add_argument("--out-dir", default=REPO / "results" / "figures", type=Path)
    args = parser.parse_args()

    done = make_figures(args.bench_dir, args.out_dir, args.throughput, args.rtf,
                        recall_csv=args.recall_csv, profiler_pair=tuple(args.profiler) if args.profiler else None)
    for name, result in done.items():
        print(f"  {name}: {result}")


if __name__ == "__main__":
    main()
