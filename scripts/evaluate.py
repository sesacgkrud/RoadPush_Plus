"""정답 목록으로 이벤트 품질을 평가해요 (GPU 불필요).

    python scripts/evaluate.py --split tune    # 조정 구간: 규칙 값을 바꿔 가며 여러 번 봐도 돼요
    python scripts/evaluate.py --split eval    # 평가 구간: 마지막에 한 번만

입력  results/events/S0x.csv, S0x.counts.csv (run_events.py의 결과), labels/gt/S0x.csv (직접 만든 정답)
출력  results/events/<split>_summary.csv, _matches.csv, _c1.csv, _meta.json
"""

import argparse
import sys
from pathlib import Path

from rp_plus.eval.run import run_evaluation

REPO = Path(__file__).resolve().parents[1]


def pct(value) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description="이벤트 CSV + 정답 목록 → 정밀도·재현율")
    parser.add_argument("--split", required=True, choices=["tune", "eval"])
    parser.add_argument("--overwrite", action="store_true", help="평가 구간 결과가 이미 있어도 다시 계산해요")
    args = parser.parse_args()

    try:
        result = run_evaluation(REPO, args.split, overwrite=args.overwrite)
    except FileExistsError as exc:
        sys.exit(str(exc))

    name = "조정 구간" if args.split == "tune" else "평가 구간"
    print(f"[{name}] 허용 오차 ±{result['tolerance_sec']}초, 규칙 값 {', '.join(result['params_ids']) or '–'}")
    print(f"{'Stream':<8}{'type':<6}{'정답':>6}{'엔진':>6}{'TP':>5}{'FP':>5}{'FN':>5}{'정밀도':>9}{'재현율':>9}")
    for row in result["summary"]:
        print(f"{row['stream_id']:<8}{row['type']:<6}{row['n_gt']:>6}{row['n_engine']:>6}{row['tp']:>5}"
              f"{row['fp']:>5}{row['fn']:>5}{pct(row['precision']):>9}{pct(row['recall']):>9}")
    for stream_id, reason in result["streams_skipped"].items():
        print(f"  건너뜀: {stream_id} ({reason})")
    if not result["streams_evaluated"]:
        print("  채점한 Stream이 없어요.")
    print(f"저장: results/events/{args.split}_summary.csv, _matches.csv, _c1.csv, _meta.json")


if __name__ == "__main__":
    main()
