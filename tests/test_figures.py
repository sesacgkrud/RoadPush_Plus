"""그림 그리기 테스트 (M5-4). 가짜 결과 CSV로 파일이 제대로 만들어지는지 봐요.

그림이 보기 좋은지는 테스트로 알 수 없어서, 모양을 바꾼 뒤에는 직접 열어 확인해요.
여기의 숫자는 모양 확인용 가짜 값이에요.
"""

import csv
from pathlib import Path

import cv2
import pytest

from rp_plus.figures import make_figures, plot_profiler, plot_rtf, plot_speed_vs_recall, plot_throughput, setup_font


@pytest.fixture(autouse=True)
def font():
    setup_font()


def image_size(path):
    image = cv2.imread(str(path))
    assert image is not None, f"그림을 읽을 수 없어요: {path}"
    return image.shape[1], image.shape[0]


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


SUMMARY = [
    {"run_id": "B0", "n_streams": 4, "throughput_fps_median": 30.0, "throughput_cv": 0.04, "rtf_median": 0.75},
    {"run_id": "X1", "n_streams": 4, "throughput_fps_median": 80.0, "throughput_cv": 0.03, "rtf_median": 2.0},
    {"run_id": "X4_1", "n_streams": 1, "throughput_fps_median": 31.0, "throughput_cv": 0.02, "rtf_median": 3.1},
    {"run_id": "X4_8", "n_streams": 8, "throughput_fps_median": 72.0, "throughput_cv": 0.05, "rtf_median": 0.9},
]
PROFILE = [
    {"name": "(합계)", "a_self_cpu_ms_per_frame": 9.0, "b_self_cpu_ms_per_frame": 3.0,
     "a_self_cuda_ms_per_frame": 3.0, "b_self_cuda_ms_per_frame": 2.8},
    {"name": "aten::conv2d", "a_self_cpu_ms_per_frame": 3.0, "b_self_cpu_ms_per_frame": 1.0,
     "a_self_cuda_ms_per_frame": 1.2, "b_self_cuda_ms_per_frame": 1.1},
    {"name": "only_in_a", "a_self_cpu_ms_per_frame": 1.0, "b_self_cpu_ms_per_frame": "",
     "a_self_cuda_ms_per_frame": 0.2, "b_self_cuda_ms_per_frame": ""},
]


def test_each_plot_writes_a_png(tmp_path):
    rows = [{k: str(v) for k, v in r.items()} for r in SUMMARY]
    assert image_size(plot_throughput(rows[:2], tmp_path / "a.png")) == (1280, 760)
    assert image_size(plot_rtf(rows[2:], tmp_path / "b.png")) == (1280, 760)
    recall = [{"label": "n·640", "throughput_fps": 80, "recall": 0.55},
              {"label": "s·960", "throughput_fps": 30, "recall": 0.82}]
    assert image_size(plot_speed_vs_recall(recall, tmp_path / "c.png")) == (1280, 840)
    profile = [{k: str(v) for k, v in r.items()} for r in PROFILE]
    width, _height = image_size(plot_profiler(profile, "B0", "X1", tmp_path / "d.png"))
    assert width == 1800


def test_throughput_without_cv_still_draws(tmp_path):
    # 반복이 한 번뿐이면 CV가 비어 있어요. 오차 막대 없이 그려요.
    rows = [{"run_id": "B0", "throughput_fps_median": "30.0", "throughput_cv": ""}]
    assert plot_throughput(rows, tmp_path / "one.png").is_file()


def test_make_figures_draws_what_it_can_and_explains_the_rest(tmp_path):
    bench, out = tmp_path / "bench", tmp_path / "figures"
    bench.mkdir()
    write_csv(bench / "summary.csv", SUMMARY)
    write_csv(bench / "profiler_B0_vs_X1.csv", PROFILE)

    done = make_figures(bench, out, throughput_runs=["B0", "X1"], rtf_runs=["X4_1", "X4_8"],
                        profiler_pair=("B0", "X1"))
    assert Path(done["throughput"]).name == "throughput.png" and Path(done["throughput"]).is_file()
    assert Path(done["rtf"]).is_file() and Path(done["profiler"]).is_file()
    assert done["speed_vs_recall"].startswith("건너뜀")          # 재현율 표를 주지 않았어요


def test_make_figures_does_not_draw_with_missing_runs(tmp_path):
    # 일부 실험만 있는 채로 그리면 "다 잰 것처럼" 보이는 그림이 돼요. 빠진 실험을 알려 주고 그리지 않아요.
    bench = tmp_path / "bench"
    bench.mkdir()
    write_csv(bench / "summary.csv", SUMMARY)
    done = make_figures(bench, tmp_path / "figures", throughput_runs=["B0", "X1", "X2"], rtf_runs=[])
    assert done["throughput"].startswith("건너뜀") and "X2" in done["throughput"]
    assert not (tmp_path / "figures" / "throughput.png").exists()
    assert done["rtf"].startswith("건너뜀") and done["profiler"].startswith("건너뜀")


def test_make_figures_without_any_results(tmp_path):
    done = make_figures(tmp_path / "bench", tmp_path / "figures", throughput_runs=["B0"], rtf_runs=["X4_1"])
    assert all(value.startswith("건너뜀") for value in done.values())
