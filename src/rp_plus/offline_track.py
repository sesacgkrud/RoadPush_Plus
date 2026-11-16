"""영상 하나를 탐지·추적해서 추적 로그를 만들어요 (M1-4, GPU 사용).

    영상 ─▶ video.iter_analysis_frames ─▶ model.track(persist=True) ─▶ 추적 로그 CSV

이 모듈은 Ultralytics를 쓰지만, import하는 것만으로는 불러오지 않아요 (run_tracklog 안에서 불러와요).

확인한 버전: ultralytics 8.4.215
- model.track(frame, persist=True)는 모델 객체 안의 추적기 하나를 프레임 사이에 이어서 써요.
  그래서 Stream마다 YOLO 객체를 새로 만들어요 (한 객체로 여러 영상을 돌리면 ID가 섞여요).
- 결과 r.boxes 에서 id / xyxy / conf / cls 를 읽어요. 추적된 대상이 없으면 r.boxes.id 는 None.
- xyxy 는 원본 해상도 픽셀 좌표예요.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from rp_plus.bench.env import collect_env
from rp_plus.config import StreamSpec
from rp_plus.pipeline.common import precision_kwargs
from rp_plus.tracklog import write_frames, write_tracklog
from rp_plus.video import analysis_fps_actual, compute_stride, iter_analysis_frames, probe


def boxes_to_rows(stream_id: str, frame_idx: int, ts: float, ids, xyxy, conf, cls, names: dict) -> list[dict]:
    """한 프레임의 추적 결과(배열들)를 추적 로그 줄(dict)로 바꿔요.

    ids가 None이면(추적된 대상 없음) 빈 목록이에요.
    """
    if ids is None:
        return []
    rows = []
    for track_id, box, score, cls_id in zip(ids, xyxy, conf, cls):
        cls_id = int(cls_id)
        rows.append({
            "stream_id": stream_id, "frame_idx": frame_idx, "media_ts": ts, "track_id": int(track_id),
            "cls_id": cls_id, "cls_name": names[cls_id], "conf": float(score),
            "x1": float(box[0]), "y1": float(box[1]), "x2": float(box[2]), "y2": float(box[3]),
        })
    return rows


def run_tracklog(spec: StreamSpec, analysis_fps: float, cfg: dict, repo, out_dir, frames_dir,
                 config_name: str | None = None) -> dict:
    """Stream 하나의 사용 구간(clip)을 추적해서 파일로 저장하고, 실행 조건(dict)을 돌려줘요.

    만드는 파일:
    - out_dir/<id>.csv          추적 로그
    - out_dir/<id>.frames.csv   분석한 프레임 목록
    - out_dir/<id>.meta.json    실행 조건 (설정, 영상 정보, 환경)
    - frames_dir/<id>.jpg       첫 분석 프레임 (구역을 그릴 때 배경으로 써요. 커밋하지 않아요)
    """
    from ultralytics import YOLO

    repo, out_dir, frames_dir = Path(repo), Path(out_dir), Path(frames_dir)
    video_path = repo / spec.path
    info = probe(video_path)
    stride = compute_stride(info.fps, analysis_fps)

    model = YOLO(cfg["model"])          # Stream마다 새 객체 = 새 추적기
    tracker_path = str(repo / cfg["tracker"])

    rows: list[dict] = []
    frames: list[tuple[int, float]] = []
    t0 = time.perf_counter()
    for frame_idx, ts, frame in iter_analysis_frames(video_path, stride, clip=spec.clip):
        if not frames:
            frames_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(frames_dir / f"{spec.id}.jpg"), frame)
        result = model.track(
            frame, persist=True, tracker=tracker_path,
            classes=cfg["classes"], imgsz=cfg["imgsz"], conf=cfg["conf"],
            device=cfg["device"], verbose=False, **precision_kwargs(cfg["half"]),
        )[0]
        boxes = result.boxes
        ids = None if boxes.id is None else boxes.id.cpu().numpy()
        rows += boxes_to_rows(spec.id, frame_idx, ts, ids,
                              boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy(),
                              result.names)
        frames.append((frame_idx, ts))
    wall_sec = time.perf_counter() - t0

    write_tracklog(out_dir / f"{spec.id}.csv", rows)
    write_frames(out_dir / f"{spec.id}.frames.csv", frames)

    meta = {
        "stream_id": spec.id,
        "video": {"path": spec.path, "fps": info.fps, "width": info.width, "height": info.height,
                  "frame_count": info.frame_count, "duration_sec": info.duration_sec},
        "source_fps_in_config": spec.source_fps,
        "clip": list(spec.clip),
        "analysis_fps_target": analysis_fps,
        "stride": stride,
        "analysis_fps_actual": analysis_fps_actual(info.fps, stride),
        "n_frames": len(frames),
        "n_rows": len(rows),
        "n_tracks": len({r["track_id"] for r in rows}),
        "wall_sec": wall_sec,       # 참고용. 성능 보고에는 쓰지 않아요 (측정 조건을 고정한 실험이 아님)
        "tracklog_config": cfg,
        "tracker_params": _read_yaml(tracker_path),
        "env": collect_env(config=config_name),
    }
    with (out_dir / f"{spec.id}.meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=_jsonable)
    return meta


def _read_yaml(path) -> dict:
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _jsonable(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return str(value)
