"""결과 CSV로 보고용 그림을 그려요 (docs/05 8절, M5-4).

그림 4종:
1. 실험별 처리량 막대 + 반복 사이의 흔들림(오차 막대)
2. Stream 수별 RTF 선 그래프와 RTF = 1 기준선
3. 처리량 대 E1 재현율 산점도 (모델·해상도 조합)
4. Profiler: 두 실행의 상위 연산 시간 비교

숫자는 results/ 의 CSV에서만 읽어요. 이 모듈은 숫자를 만들지 않아요.

그리는 원칙 (README에 넣는 정지 이미지 기준):
- 한 계열이면 막대를 모두 같은 색으로. 색은 "누구인지"를 구분할 때만 써요.
- 축은 하나만. 단위가 다른 두 값은 그림을 나눠요 (Profiler의 CPU·GPU는 나란한 두 칸).
- 글자는 검정 계열로만 쓰고 데이터 색을 입히지 않아요. 격자와 축은 옅은 실선.
- 두 계열 색(파랑 #2a78d6, 주황 #eb6834)은 색각 이상 시뮬레이션 검증을 통과한 조합이에요.
- 정지 이미지라 마우스를 올려 값을 볼 수 없으니, 값은 막대 끝·점 옆에 직접 적고
  같은 숫자가 CSV(summary.csv 등)에 그대로 있어요.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")       # 화면 없이 파일로만 그려요
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from matplotlib.transforms import IdentityTransform  # noqa: E402

# 색 (밝은 바탕 기준)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ("#2a78d6", "#eb6834")      # 계열 1(파랑), 계열 2(주황). 순서를 바꾸지 않아요

DPI = 200
PX = DPI / 100.0                     # "화면 픽셀" 한 칸이 이 그림에서 몇 점인지
BAR_PX = 24                          # 막대 두께 상한
ROUND_PX = 4                         # 막대 끝의 둥근 모서리

# 한글 글꼴 후보. 찾지 못하면 영어 글자로 그려요 (네모로 깨지는 것보다 나아요).
_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/mnt/c/Windows/Fonts/malgun.ttf",
    "C:/Windows/Fonts/malgun.ttf",
)
_korean = False


def setup_font() -> bool:
    """한글을 그릴 수 있는 글꼴을 찾아 설정해요. 찾았는지를 돌려줘요."""
    global _korean
    for path in _FONT_CANDIDATES:
        if Path(path).is_file():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            _korean = True
            break
    else:
        plt.rcParams["font.family"] = "DejaVu Sans"
        _korean = False
    plt.rcParams["axes.unicode_minus"] = False
    return _korean


def L(ko: str, en: str) -> str:
    """한글 글꼴이 있으면 한글, 없으면 영어 글자."""
    return ko if _korean else en


# ---------- 그림 1: 실험별 처리량 ----------

def plot_throughput(rows: list[dict], out_path) -> Path:
    """실험별 처리량(3회 중앙값) 막대. 오차 막대는 반복 사이의 표준편차(중앙값 × CV)예요.

    rows: summary.csv의 줄 (run_id, throughput_fps_median, throughput_cv).
    """
    labels = [r["run_id"] for r in rows]
    values = [float(r["throughput_fps_median"]) for r in rows]
    errors = [float(r["throughput_cv"]) * v if r.get("throughput_cv") not in (None, "") else 0.0
              for r, v in zip(rows, values)]

    fig, ax = _new_figure(6.4, 3.8)
    _style_axes(ax, grid_axis="y")
    ax.set_xlim(-0.5, len(values) - 0.5)
    ax.set_ylim(0, max(v + e for v, e in zip(values, errors)) * 1.18)
    ax.set_xticks(range(len(values)), labels)
    ax.set_ylabel(L("처리량 (FPS)", "Throughput (FPS)"), color=INK_SECONDARY)
    _title(ax, L("실험별 처리량", "Throughput by experiment"),
           L("3회 반복의 중앙값 · 오차 막대는 반복 사이의 표준편차", "Median of 3 runs · error bars: std across runs"))

    for x, (value, error) in enumerate(zip(values, errors)):
        _vbar(fig, ax, x, value, SERIES[0])
        if error > 0:
            ax.errorbar(x, value, yerr=error, color=INK_SECONDARY, linewidth=1, capsize=3, capthick=1, zorder=4)
        ax.annotate(f"{value:.1f}", (x, value + error), xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color=INK)
    return _save(fig, out_path)


# ---------- 그림 2: Stream 수별 RTF ----------

def plot_rtf(rows: list[dict], out_path) -> Path:
    """Stream 수별 RTF(처리 속도 배율). RTF가 1 이상이면 실시간 처리가 가능해요.

    rows: summary.csv의 줄 (n_streams, rtf_median).
    """
    points = sorted((int(float(r["n_streams"])), float(r["rtf_median"])) for r in rows)
    xs, ys = [p[0] for p in points], [p[1] for p in points]

    fig, ax = _new_figure(6.4, 3.8)
    _style_axes(ax, grid_axis="y")
    ax.set_xlim(min(xs) - 0.5, max(xs) + 0.9)
    ax.set_ylim(0, max(max(ys), 1.0) * 1.2)
    ax.set_xticks(xs)
    ax.set_xlabel(L("동시에 처리한 Stream 수", "Number of streams"), color=INK_SECONDARY)
    ax.set_ylabel("RTF", color=INK_SECONDARY)
    _title(ax, L("Stream 수별 처리 속도 배율 (RTF)", "Real-time factor by number of streams"),
           L("RTF = 처리량 ÷ (Stream 수 × 분석 FPS) · 1 이상이면 실시간 처리 가능",
             "RTF = throughput ÷ (streams × analysis FPS) · real-time when ≥ 1"))

    # 기준선: 데이터가 아니라 "넘어야 하는 선"이라 축 색의 얇은 선과 글자로만 표시해요.
    ax.axhline(1.0, color=INK_MUTED, linewidth=1, zorder=2)
    # 설명은 왼쪽 끝에 둬요. RTF는 Stream이 늘수록 내려가서, 오른쪽 끝은 데이터 점과 겹치기 쉬워요.
    ax.annotate(L("RTF = 1 (실시간 기준)", "RTF = 1 (real-time)"), (ax.get_xlim()[0], 1.0), xytext=(4, 4),
                textcoords="offset points", ha="left", va="bottom", fontsize=8, color=INK_SECONDARY)

    ax.plot(xs, ys, color=SERIES[0], linewidth=2, solid_joinstyle="round", solid_capstyle="round", zorder=3)
    ax.plot(xs, ys, linestyle="none", marker="o", markersize=7, markerfacecolor=SERIES[0],
            markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4)      # 점 둘레의 바탕색 테
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 9), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color=INK)
    return _save(fig, out_path)


# ---------- 그림 3: 처리량 대 재현율 ----------

def plot_speed_vs_recall(rows: list[dict], out_path) -> Path:
    """모델·해상도 조합별 처리량(가로)과 E1 재현율(세로). 오른쪽 위가 "빠르고 잘 잡는" 쪽이에요.

    rows: label(조합 이름), throughput_fps, recall(0~1).
    점이 몇 개뿐이라 색으로 나누지 않고 점 옆에 이름을 직접 적어요.
    """
    xs = [float(r["throughput_fps"]) for r in rows]
    ys = [float(r["recall"]) * 100 for r in rows]

    fig, ax = _new_figure(6.4, 4.2)
    _style_axes(ax, grid_axis="both")
    pad = (max(xs) - min(xs)) * 0.25 or 1.0
    ax.set_xlim(max(0, min(xs) - pad), max(xs) + pad)
    ax.set_ylim(0, 105)
    ax.set_xlabel(L("처리량 (FPS)", "Throughput (FPS)"), color=INK_SECONDARY)
    ax.set_ylabel(L("E1 재현율 (%)", "E1 recall (%)"), color=INK_SECONDARY)
    _title(ax, L("속도와 탐지 품질의 맞바꿈", "Speed vs detection quality"),
           L("모델·해상도 조합별 · 오른쪽 위일수록 빠르고 잘 잡음", "By model and image size · upper right is better"))

    ax.plot(xs, ys, linestyle="none", marker="o", markersize=8, markerfacecolor=SERIES[0],
            markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
    for row, x, y in zip(rows, xs, ys):
        ax.annotate(f"{row['label']}  ({y:.0f}%)", (x, y), xytext=(8, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=9, color=INK)
    return _save(fig, out_path)


# ---------- 그림 4: Profiler 비교 ----------

def plot_profiler(rows: list[dict], name_a: str, name_b: str, out_path, top: int = 8) -> Path:
    """두 실행의 프레임당 연산 시간 비교. 왼쪽 칸은 Self CPU, 오른쪽 칸은 Self CUDA예요.

    rows: profiler_<a>_vs_<b>.csv의 줄. 맨 위 "(합계)" 줄도 "전체"로 같이 그려요.
    CPU와 GPU 시간은 뜻이 다른 값이라 한 축에 섞지 않고 칸을 나눠요.
    """
    rows = rows[:top + 1]
    names = [L("전체", "Total") if r["name"].startswith("(") else _short(r["name"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 0.42 * len(rows) + 1.9), dpi=DPI, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.24, right=0.97, top=0.80, bottom=0.14, wspace=0.16)   # 두 칸의 눈금 숫자가 안 겹치게
    panels = ((axes[0], "self_cpu_ms_per_frame", L("Self CPU (ms/프레임)", "Self CPU (ms/frame)")),
              (axes[1], "self_cuda_ms_per_frame", L("Self CUDA (ms/프레임)", "Self CUDA (ms/frame)")))
    offset = 0.19
    for ax, key, xlabel in panels:
        _style_axes(ax, grid_axis="x")
        values_a = [_float(r.get(f"a_{key}")) for r in rows]
        values_b = [_float(r.get(f"b_{key}")) for r in rows]
        ax.set_xlim(0, max(values_a + values_b + [1e-9]) * 1.12)
        ax.set_ylim(len(rows) - 0.5, -0.5)                     # 위에서부터 큰 순서
        ax.set_yticks(range(len(rows)), names)
        ax.set_xlabel(xlabel, color=INK_SECONDARY)
        fig.canvas.draw()
        for y, (va, vb) in enumerate(zip(values_a, values_b)):
            _hbar(fig, ax, y - offset, va, SERIES[0], thickness_px=12)
            _hbar(fig, ax, y + offset, vb, SERIES[1], thickness_px=12)

    fig.text(0.24, 0.94, L("연산별 시간 비교 (Profiler)", "Time by operation (profiler)"),
             fontsize=12, color=INK, ha="left", va="center")
    fig.text(0.24, 0.885, L("프레임 한 장에 쓰인 시간 · 탐지·추적 부분만", "Time spent per frame · detection and tracking only"),
             fontsize=9, color=INK_SECONDARY, ha="left", va="center")
    # 범례: 두 계열이라 항상 그려요. 글자는 검정 계열, 색은 옆의 네모가 맡아요.
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[0]), plt.Rectangle((0, 0), 1, 1, color=SERIES[1])]
    fig.legend(handles, [name_a, name_b], loc="upper right", bbox_to_anchor=(0.97, 0.98), ncol=2,
               frameon=False, fontsize=9, labelcolor=INK_SECONDARY, handlelength=1.0, handleheight=1.0)
    return _save(fig, out_path, draw=False)


# ---------- 결과 폴더에서 한꺼번에 ----------

def make_figures(bench_dir, out_dir, throughput_runs: list[str], rtf_runs: list[str],
                 recall_csv=None, profiler_pair: tuple[str, str] | None = None) -> dict[str, str]:
    """results/bench 의 CSV로 그릴 수 있는 그림을 모두 그려요.

    {그림 이름: 저장 경로 또는 "건너뜀: 이유"}를 돌려줘요. 입력이 없는 그림은 그리지 않아요.
    """
    setup_font()
    bench_dir, out_dir = Path(bench_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {r["run_id"]: r for r in _read_csv(bench_dir / "summary.csv")}
    done: dict[str, str] = {}

    def pick(run_ids):
        missing = [r for r in run_ids if r not in summary]
        return [summary[r] for r in run_ids if r in summary], missing

    rows, missing = pick(throughput_runs)
    done["throughput"] = (str(plot_throughput(rows, out_dir / "throughput.png")) if rows and not missing
                          else _skip(f"summary.csv에 없는 실험: {', '.join(missing) or '지정 없음'}"))
    rows, missing = pick(rtf_runs)
    done["rtf"] = (str(plot_rtf(rows, out_dir / "rtf_by_streams.png")) if rows and not missing
                   else _skip(f"summary.csv에 없는 실험: {', '.join(missing) or '지정 없음'}"))

    recall_rows = _read_csv(recall_csv) if recall_csv else []
    done["speed_vs_recall"] = (str(plot_speed_vs_recall(recall_rows, out_dir / "speed_vs_recall.png"))
                               if recall_rows else _skip("처리량·재현율 표가 없음"))

    done["profiler"] = _skip("비교할 두 실행이 지정되지 않음")
    if profiler_pair:
        a, b = profiler_pair
        rows = _read_csv(bench_dir / f"profiler_{a}_vs_{b}.csv")
        done["profiler"] = (str(plot_profiler(rows, a, b, out_dir / f"profiler_{a}_vs_{b}.png")) if rows
                            else _skip(f"profiler_{a}_vs_{b}.csv가 없음"))
    return done


# ---------- 내부 도구 ----------

def _new_figure(width: float, height: float):
    fig, ax = plt.subplots(figsize=(width, height), dpi=DPI)
    fig.patch.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.12, right=0.96, top=0.80, bottom=0.16)
    return fig, ax


def _style_axes(ax, grid_axis: str) -> None:
    """옅은 실선 격자, 바닥 축만 남기기, 글자는 검정 계열."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8, linestyle="-", zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    if grid_axis == "x":                       # 가로 막대: 왼쪽이 기준선
        ax.spines["left"].set_visible(True)
        ax.spines["left"].set_color(AXIS)
        ax.spines["bottom"].set_visible(False)
    ax.tick_params(colors=INK_MUTED, labelsize=9, length=0)
    for label in ax.get_yticklabels() + ax.get_xticklabels():
        label.set_color(INK_SECONDARY)


def _title(ax, title: str, subtitle: str) -> None:
    ax.text(0, 1.17, title, transform=ax.transAxes, fontsize=12, color=INK, ha="left", va="bottom")
    ax.text(0, 1.07, subtitle, transform=ax.transAxes, fontsize=9, color=INK_SECONDARY, ha="left", va="bottom")


def _vbar(fig, ax, x: float, value: float, color: str, thickness_px: float = BAR_PX) -> None:
    """세로 막대: 위쪽 끝만 둥글고 바닥은 각져요. 두께는 화면 기준 thickness_px로 고정이에요."""
    fig.canvas.draw()
    cx, y0 = ax.transData.transform((x, 0))
    _cx, y1 = ax.transData.transform((x, value))
    half, r = thickness_px * PX / 2, min(ROUND_PX * PX, max(0.0, (y1 - y0)))
    verts = [(cx - half, y0), (cx - half, y1 - r), (cx - half, y1), (cx - half + r, y1),
             (cx + half - r, y1), (cx + half, y1), (cx + half, y1 - r), (cx + half, y0), (cx - half, y0)]
    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3,
             MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY]
    fig.add_artist(PathPatch(MplPath(verts, codes), transform=IdentityTransform(), facecolor=color,
                             edgecolor="none", zorder=3))


def _hbar(fig, ax, y: float, value: float, color: str, thickness_px: float = BAR_PX) -> None:
    """가로 막대: 오른쪽 끝만 둥글고 왼쪽(기준선)은 각져요."""
    if value <= 0:
        return
    x0, cy = ax.transData.transform((0, y))
    x1, _cy = ax.transData.transform((value, y))
    half, r = thickness_px * PX / 2, min(ROUND_PX * PX, max(0.0, x1 - x0))
    verts = [(x0, cy - half), (x1 - r, cy - half), (x1, cy - half), (x1, cy - half + r),
             (x1, cy + half - r), (x1, cy + half), (x1 - r, cy + half), (x0, cy + half), (x0, cy - half)]
    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3,
             MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY]
    fig.add_artist(PathPatch(MplPath(verts, codes), transform=IdentityTransform(), facecolor=color,
                             edgecolor="none", zorder=3))


def _save(fig, out_path, draw: bool = True) -> Path:
    # 막대를 화면 좌표로 직접 그렸기 때문에, 저장할 때 여백을 다시 계산(bbox_inches="tight")하면 안 돼요.
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    return out_path


def _short(name: str, limit: int = 30) -> str:
    return name if len(name) <= limit else name[:limit - 1] + "…"


def _float(text) -> float:
    return float(text) if text not in (None, "") else 0.0


def _read_csv(path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _skip(reason: str) -> str:
    return f"건너뜀: {reason}"
