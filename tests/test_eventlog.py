"""추적 로그 → events.csv, counts.csv 끝까지 돌려 보기 (M2-6).

영상 없이, 대본으로 만든 가짜 추적 로그를 파일로 저장한 뒤 run_events로 판정해요.
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from helpers import DT, SPOTS
from rp_plus.eventlog import COUNT_COLUMNS, EVENT_COLUMNS, EventLog, run_events
from rp_plus.tracklog import write_frames, write_tracklog

REPO = Path(__file__).resolve().parents[1]
CLS_IDS = {"person": 0, "car": 2}


def write_fake_inputs(tmp_path, zone_data, params, cast: dict[int, tuple[str, str]], stream_id="TEST"):
    """대본(cast)으로 추적 로그·프레임 목록·구역 파일·규칙 값 파일을 만들어요."""
    n_frames = max(len(script) for _cls, script in cast.values())
    rows = []
    for i in range(n_frames):
        for track_id, (cls_name, script) in cast.items():
            spot = script[i] if i < len(script) else "."
            if spot == ".":
                continue
            x, y = SPOTS[spot]
            rows.append({"stream_id": stream_id, "frame_idx": i * 3, "media_ts": i * DT, "track_id": track_id,
                         "cls_id": CLS_IDS[cls_name], "cls_name": cls_name, "conf": 0.9,
                         "x1": x - 10, "y1": y - 40, "x2": x + 10, "y2": y})
    log_dir = tmp_path / "tracklogs"
    write_tracklog(log_dir / f"{stream_id}.csv", rows)
    write_frames(log_dir / f"{stream_id}.frames.csv", [(i * 3, i * DT) for i in range(n_frames)])
    zones_path = tmp_path / "zones" / f"{stream_id}.json"
    zones_path.parent.mkdir()
    zones_path.write_text(json.dumps(zone_data), encoding="utf-8")
    params_path = tmp_path / "events.yaml"
    params_path.write_text(yaml.safe_dump(params), encoding="utf-8")
    return log_dir, zones_path, params_path


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# 차가 보도를 점유(10.0초 확정)한 동안, 사람 2가 차도로 내려가고(11.6초 확정),
# 사람 3은 보도 위 기준선을 + → − 로 지나가요(11.0초).
CAST = {
    1: ("car", "S" * 130),
    2: ("person", "." * 100 + "S" * 10 + "R" * 20),
    3: ("person", "." * 100 + "U" * 10 + "S" * 20),
}


@pytest.fixture
def inputs(tmp_path, zone_data, params):
    return write_fake_inputs(tmp_path, zone_data, params, CAST)


def test_run_events_writes_events_and_counts(tmp_path, inputs):
    log_dir, zones_path, params_path = inputs
    out_dir = tmp_path / "out"
    summary = run_events("TEST", log_dir, zones_path, params_path, out_dir)

    events = read_csv(out_dir / "TEST.csv")
    assert list(events[0]) == list(EVENT_COLUMNS)
    assert [e["type"] for e in events] == ["E2", "E1", "E1E2"]
    e2, e1, link = events
    assert e2["event_id"] == "TEST-E2-0001"
    assert float(e2["start_ts"]) == pytest.approx(0.0)
    assert float(e2["confirm_ts"]) == pytest.approx(10.0)
    assert float(e1["confirm_ts"]) == pytest.approx(11.6)
    assert e1["zone_from"] == "sidewalk_top" and e1["zone_to"] == "road_bottom"
    assert link["linked_event_id"] == "TEST-E2-0001"
    assert e1["linked_event_id"] == ""                      # 빈 값은 빈칸으로

    counts = read_csv(out_dir / "TEST.counts.csv")
    assert list(counts[0]) == list(COUNT_COLUMNS)
    assert [(c["line"], c["direction"], c["track_id"]) for c in counts] == [("L1", "-", "3")]
    assert float(counts[0]["ts"]) == pytest.approx(11.0)

    assert summary["n_events"] == {"E2": 1, "E1": 1, "E1E2": 1}
    assert summary["n_counts"] == 1


def test_ongoing_events_are_closed_at_video_end(tmp_path, inputs):
    log_dir, zones_path, params_path = inputs
    out_dir = tmp_path / "out"
    run_events("TEST", log_dir, zones_path, params_path, out_dir)
    e2, e1, link = read_csv(out_dir / "TEST.csv")
    # 마지막 프레임은 12.9초. 그때까지 진행 중이던 E2와 E1은 영상 끝으로 종료 처리돼요.
    assert float(e2["end_ts"]) == pytest.approx(12.9) and e2["end_reason"] == "video_end"
    assert float(e1["end_ts"]) == pytest.approx(12.9) and e1["end_reason"] == "video_end"
    assert link["end_ts"] == ""                             # E1E2는 연결 기록이라 종료가 없어요


def test_meta_file_records_run_conditions(tmp_path, inputs, params):
    from rp_plus.config import params_id

    log_dir, zones_path, params_path = inputs
    out_dir = tmp_path / "out"
    run_events("TEST", log_dir, zones_path, params_path, out_dir)
    meta = json.loads((out_dir / "TEST.meta.json").read_text(encoding="utf-8"))
    assert meta["stream_id"] == "TEST"
    assert meta["params_id"] == params_id(params)
    assert meta["params"]["e1_confirm_sec"] == 0.6
    assert meta["params_file"].endswith("events.yaml")
    assert meta["n_frames"] == 130
    assert set(meta["versions"]) >= {"python", "numpy", "opencv"}
    assert "git_commit" in meta


def test_no_events_still_writes_header_only_files(tmp_path, zone_data, params):
    log_dir, zones_path, params_path = write_fake_inputs(tmp_path, zone_data, params, {1: ("person", "S" * 20)})
    out_dir = tmp_path / "out"
    summary = run_events("TEST", log_dir, zones_path, params_path, out_dir)
    assert read_csv(out_dir / "TEST.csv") == []
    assert (out_dir / "TEST.csv").read_text(encoding="utf-8").strip() == ",".join(EVENT_COLUMNS)
    assert summary["n_events"] == {}


def test_event_log_keeps_one_row_per_event():
    log = EventLog()
    base = {"event_id": "S01-E1-0001", "type": "E1", "end_ts": None, "end_reason": None}
    log.add([dict(base, change="confirmed")])
    log.add([dict(base, change="ended", end_ts=3.0, end_reason="returned")])
    assert len(log.events) == 1
    assert log.events[0]["end_ts"] == 3.0
    assert "change" not in log.events[0]


# ---------- 증거 이미지까지 (M2-7) ----------

@pytest.fixture
def fake_video(tmp_path):
    """가짜 추적 로그와 프레임 번호가 맞는 400x300 잡음 영상 (390프레임)."""
    import cv2
    import numpy as np

    path = tmp_path / "TEST.mp4"
    rng = np.random.default_rng(0)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (400, 300))
    for _ in range(390):
        writer.write(rng.integers(0, 256, size=(300, 400, 3), dtype=np.uint8))
    writer.release()
    return path


def test_run_events_with_evidence_images(tmp_path, inputs, fake_video):
    import cv2

    log_dir, zones_path, params_path = inputs
    out_dir, evidence_dir = tmp_path / "out", tmp_path / "evidence"
    meta = run_events("TEST", log_dir, zones_path, params_path, out_dir, video_path=fake_video,
                      evidence_dir=evidence_dir, evidence_config=REPO / "configs" / "evidence.yaml")

    e2, e1, link = read_csv(out_dir / "TEST.csv")
    # E2와 E1은 각자 그림이 있고, E1E2는 같은 순간의 E1 그림을 가리켜요.
    assert Path(e2["evidence"]).name == "blur_TEST-E2-0001.jpg"
    assert Path(e1["evidence"]).name == "blur_TEST-E1-0001.jpg"
    assert link["evidence"] == e1["evidence"]
    assert meta["n_evidence"] == 2
    assert sorted(p.name for p in evidence_dir.iterdir()) == ["blur_TEST-E1-0001.jpg", "blur_TEST-E2-0001.jpg"]
    assert cv2.imread(str(evidence_dir / "blur_TEST-E1-0001.jpg")).shape == (300, 400, 3)


def test_without_video_evidence_column_stays_empty(tmp_path, inputs):
    log_dir, zones_path, params_path = inputs
    meta = run_events("TEST", log_dir, zones_path, params_path, tmp_path / "out")
    assert all(e["evidence"] == "" for e in read_csv(tmp_path / "out" / "TEST.csv"))
    assert meta["n_evidence"] is None


def test_script_runs_from_command_line(tmp_path, inputs):
    log_dir, zones_path, params_path = inputs
    out_dir = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "run_events.py"), "--stream", "TEST",
         "--tracklog-dir", str(log_dir), "--zones", str(zones_path),
         "--events-config", str(params_path), "--out-dir", str(out_dir)],
        capture_output=True, text=True, cwd=REPO,
    )
    assert result.returncode == 0, result.stderr
    assert "E1" in result.stdout
    assert len(read_csv(out_dir / "TEST.csv")) == 3
