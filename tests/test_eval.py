"""품질 평가 테스트 (M5-2, docs/06). 가짜 정답 목록과 가짜 이벤트로 확인해요."""

import csv
import json
from pathlib import Path

import pytest

from rp_plus.config import StreamSpec
from rp_plus.eval.gt import GtEvent, load_gt
from rp_plus.eval.score import add_totals, evaluate_stream, match_by_time, score_c1, score_events

TOL = 2.0
SPEC = StreamSpec(id="S01", path="x.mp4", source_fps=30, clip=(0.0, 180.0), split_at=72.0)


def ev(event_id, start_ts, type_="E1"):
    return {"event_id": event_id, "type": type_, "start_ts": str(start_ts), "params_id": "abc12345"}


def gt(ts, type_="E1", note="", **kw):
    return GtEvent("S01", type_, ts, note=note, **kw)


# ---------- 시각으로 짝짓기 ----------

def test_match_within_tolerance():
    assert match_by_time([10.0], [11.5], TOL) == [(0, 0)]
    assert match_by_time([10.0], [12.0], TOL) == [(0, 0)]       # 정확히 2초도 인정
    assert match_by_time([10.0], [12.1], TOL) == []


def test_each_gt_is_matched_to_one_engine_event_only():
    # 정답 하나(10초) 근처에 엔진 이벤트가 둘: 가까운 것 하나만 짝.
    assert match_by_time([9.0, 10.2], [10.0], TOL) == [(1, 0)]


def test_closest_pairs_are_matched_first():
    # 엔진 10.0, 11.0 / 정답 10.9, 12.5
    # 가장 가까운 (11.0, 10.9)를 먼저 짝지으면, 남은 10.0과 12.5는 2초를 넘어 짝이 안 돼요.
    assert match_by_time([10.0, 11.0], [10.9, 12.5], TOL) == [(1, 0)]


# ---------- 이벤트 채점 ----------

def test_score_events_counts_tp_fp_fn():
    events = [ev("a", 10.0), ev("b", 50.0), ev("c", 90.0)]
    gts = [gt(10.5), gt(30.0), gt(91.0)]
    summary, rows = score_events("S01", "E1", events, gts, TOL, "eval")
    assert (summary["tp"], summary["fp"], summary["fn"]) == (2, 1, 1)
    assert summary["precision"] == pytest.approx(2 / 3)
    assert summary["recall"] == pytest.approx(2 / 3)
    assert summary["f1"] == pytest.approx(2 / 3)
    assert [(r["result"], r["event_id"]) for r in rows] == [("TP", "a"), ("FN", None), ("FP", "b"), ("TP", "c")]
    assert rows[0]["dt_sec"] == pytest.approx(-0.5)             # 엔진이 정답보다 0.5초 빠름


def test_ambiguous_gt_is_neither_fn_nor_fp():
    # 30초의 정답은 "애매": 놓쳐도 누락이 아니고, 엔진이 잡아도 오탐이 아니에요.
    gts = [gt(10.0), gt(30.0, note="반쯤 내려섬, 애매")]
    missed, _ = score_events("S01", "E1", [ev("a", 10.0)], gts, TOL, "eval")
    assert (missed["tp"], missed["fp"], missed["fn"]) == (1, 0, 0)
    assert missed["n_gt"] == 1 and missed["n_gt_ambiguous"] == 1

    caught, rows = score_events("S01", "E1", [ev("a", 10.0), ev("b", 30.5)], gts, TOL, "eval")
    assert (caught["tp"], caught["fp"], caught["fn"]) == (1, 0, 0)
    assert caught["n_engine_ignored"] == 1
    assert [r["result"] for r in rows] == ["TP", "ignored"]


def test_real_gt_is_preferred_over_ambiguous_one():
    # 엔진 이벤트가 애매한 정답(10.2)에 더 가깝더라도, 확실한 정답(11.0)과 먼저 짝지어요.
    gts = [gt(10.2, note="애매"), gt(11.0)]
    summary, _ = score_events("S01", "E1", [ev("a", 10.0)], gts, TOL, "eval")
    assert (summary["tp"], summary["fn"], summary["n_engine_ignored"]) == (1, 0, 0)


def test_no_engine_events_and_no_gt_gives_no_ratio():
    # 0으로 나눌 수 없을 때는 0%가 아니라 "값 없음"이에요.
    summary, rows = score_events("S01", "E1", [], [], TOL, "eval")
    assert summary["precision"] is None and summary["recall"] is None and summary["f1"] is None
    assert rows == []
    only_gt, _ = score_events("S01", "E1", [], [gt(10.0)], TOL, "eval")
    assert only_gt["precision"] is None and only_gt["recall"] == 0.0


# ---------- 구간(split)과 type ----------

def test_evaluate_stream_uses_only_the_requested_split():
    # split_at = 72초. 조정 구간의 사건은 평가 구간 채점에 들어가지 않아요.
    events = [ev("tune-1", 20.0), ev("eval-1", 100.0), ev("e2", 110.0, "E2"), ev("link", 100.0, "E1E2")]
    gts = [gt(20.5), gt(100.4), gt(150.0), gt(111.0, "E2")]
    summaries, matches, _c1 = evaluate_stream(SPEC, events, [], gts, "eval", TOL)
    by_type = {s["type"]: s for s in summaries}
    assert (by_type["E1"]["tp"], by_type["E1"]["fp"], by_type["E1"]["fn"]) == (1, 0, 1)
    assert (by_type["E2"]["tp"], by_type["E2"]["fp"], by_type["E2"]["fn"]) == (1, 0, 0)
    assert "tune-1" not in {m["event_id"] for m in matches}
    assert "link" not in {m["event_id"] for m in matches}       # E1E2 행은 따로 채점하지 않아요

    tune, _, _ = evaluate_stream(SPEC, events, [], gts, "tune", TOL)
    assert {s["type"]: s["tp"] for s in tune} == {"E1": 1, "E2": 0}


def test_types_are_not_mixed():
    # 같은 시각이라도 E1 정답과 E2 이벤트는 짝이 아니에요.
    summaries, _, _ = evaluate_stream(SPEC, [ev("x", 100.0, "E2")], [], [gt(100.0, "E1")], "eval", TOL)
    by_type = {s["type"]: s for s in summaries}
    assert by_type["E1"]["fn"] == 1 and by_type["E2"]["fp"] == 1


def test_totals_are_recomputed_from_counts():
    s1, _ = score_events("S01", "E1", [ev("a", 10.0)], [gt(10.0)], TOL, "eval")                  # 1/1
    s2, _ = score_events("S02", "E1", [ev("b", 10.0), ev("c", 50.0), ev("d", 90.0)], [gt(10.0)], TOL, "eval")  # 1/3
    total = add_totals([s1, s2])[-1]
    assert total["stream_id"] == "합계" and total["type"] == "E1"
    assert (total["tp"], total["fp"], total["fn"]) == (2, 2, 0)
    assert total["precision"] == pytest.approx(0.5)             # 평균(0.67)이 아니라 합친 개수로 계산


# ---------- C1 통행량 ----------

def test_c1_counts_are_compared_inside_windows_only():
    gts = [gt(80.0, "C1_WINDOW", end_ts=110.0),
           gt(85.0, "C1", direction="+"), gt(90.0, "C1", direction="+"), gt(95.0, "C1", direction="-")]
    counts = [{"direction": "+", "ts": "85.2"}, {"direction": "+", "ts": "91.0"}, {"direction": "+", "ts": "99.0"},
              {"direction": "-", "ts": "130.0"}]                # 구간 밖은 세지 않아요
    rows = {r["direction"]: r for r in score_c1("S01", counts, gts, "eval")}
    assert (rows["+"]["n_gt"], rows["+"]["n_engine"], rows["+"]["abs_error"]) == (2, 3, 1)
    assert rows["+"]["ratio"] == pytest.approx(1.5)
    assert (rows["-"]["n_gt"], rows["-"]["n_engine"], rows["-"]["abs_error"]) == (1, 0, 1)


def test_c1_without_window_is_not_evaluated():
    assert score_c1("S01", [{"direction": "+", "ts": "85.0"}], [gt(85.0, "C1", direction="+")], "eval") == []


# ---------- 정답 목록 읽기 ----------

def write_gt(tmp_path, text):
    path = tmp_path / "S01.csv"
    path.write_text("stream_id,type,ts,end_ts,direction,note\n" + text, encoding="utf-8")
    return path


def test_load_gt(tmp_path):
    rows = load_gt(write_gt(tmp_path, "S01,E1,37.4,,,\nS01,E2,52.0,70.5,,\"흰 SUV, 가게 앞\"\n"
                                      "S01,C1,80.2,,−,\nS01,C1_WINDOW,80,110,,\nS01,E1,99.0,,,가려짐 애매\n"),
                   stream_id="S01")
    assert [r.type for r in rows] == ["E1", "E2", "C1", "C1_WINDOW", "E1"]
    assert rows[1].end_ts == 70.5 and rows[1].note == "흰 SUV, 가게 앞"
    assert rows[2].direction == "-"                             # 유니코드 빼기 기호도 받아 줘요
    assert rows[4].ambiguous and not rows[0].ambiguous


@pytest.mark.parametrize("line, message", [
    ("S01,E9,10,,,\n", "type"),
    ("S01,E1,abc,,,\n", "ts"),
    ("S01,C1,10,,,\n", "direction"),
    ("S01,C1_WINDOW,10,5,,\n", "end_ts"),
    ("S02,E1,10,,,\n", "stream_id"),
])
def test_load_gt_reports_bad_lines_with_line_number(tmp_path, line, message):
    with pytest.raises(ValueError, match=message) as info:
        load_gt(write_gt(tmp_path, "S01,E1,1,,,\n" + line), stream_id="S01")
    assert "3번째 줄" in str(info.value)


# ---------- 파일로 끝까지 ----------

@pytest.fixture
def repo(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "eval.yaml").write_text("match_tolerance_sec: 2.0\n", encoding="utf-8")
    (tmp_path / "configs" / "streams.yaml").write_text(
        "analysis_fps: 10\nstreams:\n"
        "  - {id: S01, path: a.mp4, source_fps: 30, clip: [0, 180], split_at: 72}\n"
        "  - {id: S02, path: b.mp4, source_fps: 30, clip: [0, 180], split_at: 72}\n", encoding="utf-8")
    events_dir = tmp_path / "results" / "events"
    events_dir.mkdir(parents=True)
    (events_dir / "S01.csv").write_text(
        "event_id,type,start_ts,params_id\nS01-E1-0001,E1,100.0,abc12345\nS01-E1-0002,E1,140.0,abc12345\n",
        encoding="utf-8")
    (events_dir / "S01.counts.csv").write_text("line,direction,track_id,ts\nL1,+,3,85.0\n", encoding="utf-8")
    gt_dir = tmp_path / "labels" / "gt"
    gt_dir.mkdir(parents=True)
    (gt_dir / "S01.csv").write_text(
        "stream_id,type,ts,end_ts,direction,note\nS01,E1,100.5,,,\nS01,E1,160.0,,,\n"
        "S01,C1_WINDOW,80,110,,\nS01,C1,85.5,,+,\n", encoding="utf-8")
    return tmp_path


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_run_evaluation_writes_report_files(repo):
    from rp_plus.eval.run import run_evaluation
    from rp_plus.eval.score import SUMMARY_COLUMNS

    result = run_evaluation(repo, "eval")
    out = repo / "results" / "events"
    summary = read_csv(out / "eval_summary.csv")
    assert list(summary[0]) == list(SUMMARY_COLUMNS)
    e1 = next(r for r in summary if r["stream_id"] == "S01" and r["type"] == "E1")
    assert (e1["tp"], e1["fp"], e1["fn"]) == ("1", "1", "1")
    assert e1["precision"] == "0.500" and e1["recall"] == "0.500"
    assert summary[-1]["stream_id"] == "합계"
    assert [r["result"] for r in read_csv(out / "eval_matches.csv")] == ["TP", "FP", "FN"]
    assert read_csv(out / "eval_c1.csv")[0]["abs_error"] == "0"

    meta = json.loads((out / "eval_meta.json").read_text(encoding="utf-8"))
    assert meta["streams_evaluated"] == ["S01"]
    assert meta["streams_skipped"] == {"S02": "정답 목록 없음"}
    assert meta["params_ids"] == ["abc12345"] and meta["tolerance_sec"] == 2.0
    assert result["streams_evaluated"] == ["S01"]


def test_eval_split_is_not_recomputed_silently(repo):
    # 평가 구간 점수는 한 번만. 다시 계산하려면 일부러 overwrite를 켜야 해요.
    from rp_plus.eval.run import run_evaluation

    run_evaluation(repo, "eval")
    with pytest.raises(FileExistsError, match="한 번만"):
        run_evaluation(repo, "eval")
    run_evaluation(repo, "eval", overwrite=True)


def test_tune_split_can_be_recomputed_freely(repo):
    from rp_plus.eval.run import run_evaluation

    run_evaluation(repo, "tune")
    run_evaluation(repo, "tune")
    assert (repo / "results" / "events" / "tune_summary.csv").is_file()
