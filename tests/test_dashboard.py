"""대시보드 테스트 (M5-5). 가짜 결과 폴더로 읽기 함수와 화면이 오류 없이 도는지 봐요."""

import json
from pathlib import Path

import pytest

from rp_plus.dashboard_data import evidence_image, list_streams, load_bench, load_eval, load_stream, percent

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def results_repo(tmp_path):
    events = tmp_path / "results" / "events"
    events.mkdir(parents=True)
    (events / "S01.csv").write_text(
        "event_id,type,cls_name,start_ts,confirm_ts,end_ts,end_reason,zone_from,zone_to,linked_event_id,evidence\n"
        "S01-E2-0001,E2,car,0.0,10.0,,,,sidewalk,,results/evidence/blur_S01-E2-0001.jpg\n"
        "S01-E1-0001,E1,person,11.0,11.6,14.0,returned,sidewalk,road,,\n"
        "S01-E1E2-0001,E1E2,person,11.0,11.6,,,sidewalk,road,S01-E2-0001,\n", encoding="utf-8")
    (events / "S01.counts.csv").write_text("line,direction,track_id,ts\nL1,+,3,5.0\nL1,-,4,6.0\n", encoding="utf-8")
    (events / "S01.meta.json").write_text(
        json.dumps({"n_frames": 130, "params_id": "abc12345", "created_at": "2026-11-16T10:00:00+09:00"}),
        encoding="utf-8")
    (events / "eval_summary.csv").write_text(
        "split,stream_id,type,n_gt,n_engine,tp,fp,fn,precision,recall,f1\neval,S01,E1,3,3,2,1,1,0.667,0.667,0.667\n",
        encoding="utf-8")
    (events / "eval_meta.json").write_text(json.dumps({"tolerance_sec": 2.0, "params_ids": ["abc12345"]}),
                                           encoding="utf-8")
    evidence = tmp_path / "results" / "evidence"
    evidence.mkdir()
    import cv2
    import numpy as np

    picture = np.full((60, 80, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(evidence / "blur_S01-E2-0001.jpg"), picture)
    cv2.imwrite(str(evidence / "raw_S01-E1-0001.jpg"), picture)
    bench = tmp_path / "results" / "bench"
    bench.mkdir()
    (bench / "summary.csv").write_text(
        "run_id,pipeline,n_streams,model,imgsz,half,batch_size,repeats,throughput_fps_median,throughput_cv,"
        "rtf_median,lat_p95_ms_median,vram_peak_mb_max,temp_max,power_mode,gpu_name\n"
        "B0,baseline,4,yolo11n.pt,640,False,1,3,30.0,0.04,0.75,40.0,900,70,Extreme Performance,RTX\n",
        encoding="utf-8")
    return tmp_path


# ---------- 읽기 ----------

def test_list_streams_ignores_counts_and_eval_files(results_repo):
    assert list_streams(results_repo) == ["S01"]
    assert list_streams(results_repo / "nowhere") == []


def test_load_stream_counts_events_by_type(results_repo):
    data = load_stream(results_repo, "S01")
    assert data["tiles"] == {"E1": 1, "E2": 1, "E1E2": 1, "C1": 2}
    assert data["meta"]["params_id"] == "abc12345"
    assert data["video"] is None                              # 결과 영상을 아직 안 만들었어요


def test_only_blurred_evidence_is_shown(results_repo):
    events = load_stream(results_repo, "S01")["events"]
    assert evidence_image(results_repo, events[0]).name == "blur_S01-E2-0001.jpg"
    assert evidence_image(results_repo, events[1]) is None    # 증거 이미지가 없는 이벤트
    # 흐림 처리 표시(blur_)가 없는 파일은 경로가 적혀 있어도 보여 주지 않아요.
    unblurred = dict(events[1], evidence="results/evidence/raw_S01-E1-0001.jpg")
    assert evidence_image(results_repo, unblurred) is None


def test_load_bench_and_eval(results_repo):
    assert load_bench(results_repo)["summary"][0]["run_id"] == "B0"
    assert load_bench(results_repo)["figures"] == []
    evaluation = load_eval(results_repo)
    assert evaluation["summary"][0]["tp"] == "2" and evaluation["meta"]["tolerance_sec"] == 2.0


def test_missing_results_give_empty_values_not_errors(tmp_path):
    assert load_bench(tmp_path) == {"summary": [], "figures": []}
    assert load_eval(tmp_path) == {"summary": [], "c1": [], "meta": None}


def test_percent():
    assert percent("0.667") == "66.7%"
    assert percent("") == "–" and percent(None) == "–"       # 값이 없으면 0%가 아니라 "–"


# ---------- 화면 ----------

def run_app(repo, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("RP_PLUS_REPO", str(repo))
    app = AppTest.from_file(str(REPO / "app" / "dashboard.py"), default_timeout=30)
    app.run()
    assert not app.exception, app.exception
    return app


def test_app_shows_results(results_repo, monkeypatch):
    app = run_app(results_repo, monkeypatch)
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["E1 보행자 차도 이탈"] == "1" and metrics["C1 통행량"] == "2"
    assert len(app.dataframe) >= 3                           # 이벤트 목록, 성능 요약, 품질 표


def test_app_with_no_results_says_not_measured_yet(tmp_path, monkeypatch):
    # 결과가 없을 때 빈 화면이나 0이 아니라 "측정 전"이라고 말해요.
    app = run_app(tmp_path, monkeypatch)
    assert len(app.info) == 3
    assert all("측정 전" in box.value for box in app.info)
    assert len(app.metric) == 0
