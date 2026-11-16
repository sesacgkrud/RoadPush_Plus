"""구역 미리보기 그리기 테스트 (M1-6). 가짜 구역 그림은 conftest.py 참고."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from rp_plus.zones import LINE_COLOR, ZONE_COLORS, ZoneMap, draw_grid, draw_zones

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def blank():
    return np.zeros((300, 400, 3), dtype=np.uint8)     # 가짜 구역의 image_size = 400x300


def test_draw_zones_returns_new_image_and_keeps_original(blank, zone_map):
    out = draw_zones(blank, zone_map)
    assert out.shape == blank.shape
    assert out is not blank
    assert not blank.any()                               # 원본은 그대로 검은색


def test_each_zone_is_tinted_with_its_color(blank, zone_map):
    out = draw_zones(blank, zone_map, alpha=0.5, labels=False)
    # 검은 배경에 alpha 0.5로 칠하면 색의 절반이 돼요.
    assert out[30, 50].tolist() == pytest.approx([c * 0.5 for c in ZONE_COLORS["sidewalk"]], abs=2)
    assert out[220, 50].tolist() == pytest.approx([c * 0.5 for c in ZONE_COLORS["road"]], abs=2)


def test_overlap_shows_higher_priority_zone(blank, zone_map):
    # (200, 220)은 차도와 횡단보도가 겹친 곳: 판정과 똑같이 횡단보도 색이 보여야 해요.
    out = draw_zones(blank, zone_map, alpha=0.5, labels=False)
    assert out[220, 200].tolist() == pytest.approx([c * 0.5 for c in ZONE_COLORS["crosswalk"]], abs=2)


def test_line_is_drawn(blank, zone_map):
    out = draw_zones(blank, zone_map, labels=False)
    assert out[20, 200].tolist() == list(LINE_COLOR)     # 기준선 L1 (x=200) 위의 점


def test_out_of_image_reports_bad_coordinates(zone_data):
    assert ZoneMap.from_dict(zone_data).out_of_image() == []
    zone_data["zones"][0]["polygon"][1] = [900, 0]       # 화면 너비 400을 넘는 점
    zone_data["lines"][0]["p2"] = [200, 500]
    assert ZoneMap.from_dict(zone_data).out_of_image() == ["sidewalk_top", "L1"]


def test_draw_grid_marks_every_step(blank):
    out = draw_grid(blank, step=100)
    assert out[150, 100].tolist() == [255, 255, 255]     # x=100 세로선
    assert out[200, 250].tolist() == [255, 255, 255]     # y=200 가로선
    assert out[150, 150].tolist() == [0, 0, 0]           # 선 사이는 그대로
    assert not blank.any()


# ---------- scripts/draw_zones.py ----------

def run_script(*args):
    return subprocess.run([sys.executable, str(REPO / "scripts" / "draw_zones.py"), *args],
                          capture_output=True, text=True, cwd=REPO)


def test_script_draws_on_background_image(tmp_path, zone_file):
    background = tmp_path / "TEST.jpg"
    cv2.imwrite(str(background), np.full((300, 400, 3), 128, dtype=np.uint8))
    out = tmp_path / "TEST.zones.jpg"
    result = run_script("--stream", "TEST", "--zones", str(zone_file), "--image", str(background), "--out", str(out))
    assert result.returncode == 0, result.stderr
    assert cv2.imread(str(out)).shape == (300, 400, 3)


def test_script_can_draw_without_background(tmp_path, zone_file):
    out = tmp_path / "TEST.zones.jpg"
    result = run_script("--stream", "TEST", "--zones", str(zone_file), "--blank", "--grid", "100", "--out", str(out))
    assert result.returncode == 0, result.stderr
    assert cv2.imread(str(out)).shape == (300, 400, 3)


def test_script_rejects_image_of_wrong_size(tmp_path, zone_file):
    background = tmp_path / "TEST.jpg"
    cv2.imwrite(str(background), np.zeros((720, 1280, 3), dtype=np.uint8))
    result = run_script("--stream", "TEST", "--zones", str(zone_file), "--image", str(background),
                        "--out", str(tmp_path / "x.jpg"))
    assert result.returncode != 0
    assert "image_size" in result.stderr


def test_script_warns_about_points_outside_image(tmp_path, zone_data):
    zone_data["zones"][0]["polygon"][1] = [900, 0]
    path = tmp_path / "BAD.json"
    path.write_text(json.dumps(zone_data), encoding="utf-8")
    result = run_script("--stream", "BAD", "--zones", str(path), "--blank", "--out", str(tmp_path / "x.jpg"))
    assert result.returncode == 0
    assert "sidewalk_top" in result.stdout
