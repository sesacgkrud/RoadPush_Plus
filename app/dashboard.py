"""RoadPush_Plus 결과 대시보드 (Streamlit).

    streamlit run app/dashboard.py

저장된 결과 파일만 읽어서 보여 줘요. 여기서는 아무것도 계산하거나 측정하지 않아요.
결과가 아직 없는 부분은 "측정 전"으로 나와요.

저장소 위치를 바꿔 보려면 환경 변수 RP_PLUS_REPO 를 지정해요 (테스트에서 써요).
확인한 버전: streamlit 1.67.0
"""

import os
from pathlib import Path

import streamlit as st

from rp_plus.dashboard_data import evidence_image, list_streams, load_bench, load_eval, load_stream, percent

REPO = Path(os.environ.get("RP_PLUS_REPO") or Path(__file__).resolve().parents[1])
NOT_YET = "측정 전"

st.set_page_config(page_title="RoadPush_Plus 결과", layout="wide")
st.title("RoadPush_Plus 결과")
st.caption("다중 거리 영상의 보행안전 이벤트 · 저장된 결과 파일만 읽어서 보여 줘요")

tab_events, tab_bench, tab_eval = st.tabs(["이벤트", "처리 성능", "품질 평가"])

# ---------- 이벤트 ----------
with tab_events:
    streams = list_streams(REPO)
    if not streams:
        st.info(f"{NOT_YET}: results/events/ 에 이벤트 결과가 없어요. `python scripts/run_events.py --stream S01` 로 만들어요.")
    else:
        stream_id = st.selectbox("카메라 (Stream)", streams)
        data = load_stream(REPO, stream_id)
        tiles = data["tiles"]
        labels = {"E1": "E1 보행자 차도 이탈", "E2": "E2 보도 점유", "E1E2": "E1+E2 점유로 인한 차도 보행 의심",
                  "C1": "C1 통행량"}
        for column, key in zip(st.columns(4), labels):
            column.metric(labels[key], tiles[key])
        if data["meta"]:
            st.caption(f"분석 프레임 {data['meta']['n_frames']}장 · 규칙 값 {data['meta']['params_id']} · "
                       f"만든 시각 {data['meta']['created_at']}")

        left, right = st.columns([3, 2])
        with left:
            st.subheader("이벤트 목록")
            chosen = st.multiselect("종류", ["E1", "E2", "E1E2"], default=["E1", "E2", "E1E2"])
            shown = [e for e in data["events"] if e["type"] in chosen]
            columns = ["event_id", "type", "cls_name", "start_ts", "confirm_ts", "end_ts", "end_reason",
                       "zone_from", "zone_to", "linked_event_id"]
            if shown:
                st.dataframe([{c: e.get(c, "") for c in columns} for e in shown], hide_index=True,
                             use_container_width=True)
            else:
                st.write("해당하는 이벤트가 없어요.")
        with right:
            st.subheader("증거 이미지")
            with_image = [e for e in shown if evidence_image(REPO, e)] if shown else []
            if with_image:
                picked = st.selectbox("이벤트", [e["event_id"] for e in with_image])
                event = next(e for e in with_image if e["event_id"] == picked)
                st.image(str(evidence_image(REPO, event)),
                         caption=f"{picked} · 확정 {float(event['confirm_ts']):.1f}초 (얼굴·번호판 부근 흐림 처리)")
            else:
                st.write(f"{NOT_YET}: 증거 이미지는 `run_events.py --evidence` 로 만들어요.")

        st.subheader("결과 영상")
        if data["video"]:
            st.video(str(data["video"]))
        else:
            st.write(f"{NOT_YET}: `python scripts/render_video.py --stream {stream_id}` 로 만들어요.")

# ---------- 처리 성능 ----------
with tab_bench:
    bench = load_bench(REPO)
    if not bench["summary"]:
        st.info(f"{NOT_YET}: results/bench/summary.csv 가 없어요. 성능 실험(B0, X1, …)을 실행한 뒤에 나와요.")
    else:
        first = bench["summary"][0]
        st.caption(f"측정 조건: {first.get('gpu_name') or '–'} · 성능 모드 {first.get('power_mode') or '–'} · "
                   "값은 반복 측정의 중앙값")
        st.subheader("실험별 요약")
        st.dataframe([{
            "실험": r["run_id"], "파이프라인": r["pipeline"], "Stream 수": r["n_streams"], "모델": r["model"],
            "해상도": r["imgsz"], "FP16": r["half"], "batch": r["batch_size"], "반복": r["repeats"],
            "처리량 (FPS)": r["throughput_fps_median"], "CV": percent(r["throughput_cv"]),
            "RTF": r["rtf_median"], "지연 P95 (ms)": r["lat_p95_ms_median"],
            "VRAM 최대 (MB)": r["vram_peak_mb_max"], "최고 온도 (°C)": r["temp_max"],
        } for r in bench["summary"]], hide_index=True, use_container_width=True)
        st.caption("RTF = 처리량 ÷ (Stream 수 × 분석 FPS). 1 이상이면 Stream당 10 FPS 기준 실시간 처리가 가능해요. "
                   "저장된 영상 파일로 잰 값이에요.")
    st.subheader("그림")
    if bench["figures"]:
        for path in bench["figures"]:
            st.image(str(path))
    else:
        st.write(f"{NOT_YET}: `python scripts/make_figures.py …` 로 results/figures/ 에 그려요.")

# ---------- 품질 평가 ----------
with tab_eval:
    evaluation = load_eval(REPO)
    if not evaluation["summary"]:
        st.info(f"{NOT_YET}: 평가 구간 점수가 없어요. 정답 목록을 만든 뒤 `python scripts/evaluate.py --split eval` 로 계산해요.")
    else:
        meta = evaluation["meta"] or {}
        st.caption(f"평가 구간 · 허용 오차 ±{meta.get('tolerance_sec', '–')}초 · "
                   f"규칙 값 {', '.join(meta.get('params_ids', [])) or '–'} · 직접 만든 정답 목록 기준 (소규모 표본)")
        st.subheader("이벤트 정밀도·재현율")
        st.dataframe([{
            "Stream": r["stream_id"], "종류": r["type"], "정답 수": r["n_gt"], "엔진 수": r["n_engine"],
            "맞음 (TP)": r["tp"], "오탐 (FP)": r["fp"], "누락 (FN)": r["fn"],
            "정밀도": percent(r["precision"]), "재현율": percent(r["recall"]),
        } for r in evaluation["summary"]], hide_index=True, use_container_width=True)
        if evaluation["c1"]:
            st.subheader("통행량 (C1) 구간별 비교")
            st.dataframe([{
                "Stream": r["stream_id"], "구간 (초)": f"{r['window_start']}~{r['window_end']}", "방향": r["direction"],
                "정답 수": r["n_gt"], "엔진 수": r["n_engine"], "차이": r["abs_error"],
            } for r in evaluation["c1"]], hide_index=True, use_container_width=True)
