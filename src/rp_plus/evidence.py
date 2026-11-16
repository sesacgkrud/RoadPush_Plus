"""증거 이미지 만들기와 흐림 처리 (docs/04 9절).

이벤트가 확정된 프레임에 구역·박스·이벤트 코드를 그려 저장해요.
저장 전에 사람 박스의 위쪽(얼굴 부근)과 차량 박스의 아래쪽(번호판 부근)을 흐리게 해요.

주의: 박스를 기준으로 한 단순한 규칙이에요. 탐지되지 않은 사람·차량, 박스가 어긋난 경우는
흐려지지 않으니 커밋 전에 반드시 눈으로 확인해요 (CLAUDE.md 절대 규칙 4).

수업 밖 기술: 가우시안 흐림으로 얼굴·번호판 부근 가리기.
이 모듈은 GPU·Ultralytics를 쓰지 않아요.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from rp_plus.events import PERSON, VEHICLES, Detection
from rp_plus.tracklog import iter_frames
from rp_plus.video import read_frames_at
from rp_plus.zones import ZoneMap, _put_text, draw_zones

SUBJECT_COLOR = (0, 0, 255)       # 이벤트 대상: 빨강
OTHER_COLOR = (200, 200, 200)     # 그 밖의 탐지: 회색


def blur_detections(image: np.ndarray, dets: list[Detection], cfg: dict) -> np.ndarray:
    """탐지된 사람의 얼굴 부근과 차량의 번호판 부근을 흐리게 한 새 이미지를 돌려줘요.

    신뢰도가 낮은 탐지도 모두 흐려요. 이벤트 판정과 달리 여기서는 넉넉한 쪽이 안전해요.
    """
    out = image.copy()
    height, width = out.shape[:2]
    for det in dets:
        x1, y1, x2, y2 = det.xyxy
        box_h = y2 - y1
        if det.cls_name == PERSON:
            y2 = y1 + box_h * cfg["person_top_frac"]          # 위쪽만
        elif det.cls_name in VEHICLES:
            y1 = y2 - box_h * cfg["vehicle_bottom_frac"]      # 아래쪽만
        else:
            continue
        # 화면 안쪽으로 자르고 정수 좌표로.
        xa, ya = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
        xb, yb = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))
        if xb <= xa or yb <= ya:
            continue
        region = out[ya:yb, xa:xb]
        # 흐림 크기(커널)는 홀수여야 해요. 영역이 클수록 크게, 작아도 min_kernel 이상.
        kernel = max(cfg["min_kernel"], int(min(xb - xa, yb - ya) * cfg["blur_strength"])) | 1
        out[ya:yb, xa:xb] = cv2.GaussianBlur(region, (kernel, kernel), 0)
    return out


def render_evidence(frame: np.ndarray, zone_map: ZoneMap, dets: list[Detection], event: dict, cfg: dict) -> np.ndarray:
    """증거 이미지 한 장: 흐림 처리 → 구역 → 박스 → 이벤트 설명 순서로 그려요.

    흐림을 먼저 하는 이유: 나중에 하면 박스 선과 글자까지 뭉개지기 때문이에요.
    """
    out = blur_detections(frame, dets, cfg)
    out = draw_zones(out, zone_map, alpha=cfg["zone_alpha"], labels=False)
    for det in dets:
        is_subject = det.track_id == event["track_id"]
        x1, y1, x2, y2 = (int(round(v)) for v in det.xyxy)
        cv2.rectangle(out, (x1, y1), (x2, y2), SUBJECT_COLOR if is_subject else OTHER_COLOR, 2 if is_subject else 1)
        if is_subject:
            _put_text(out, f"{event['type']} #{det.track_id}", (x1, max(12, y1 - 6)), SUBJECT_COLOR)
    caption = f"{event['event_id']}  t={event['confirm_ts']:.1f}s"
    _put_text(out, caption, (8, 20), (255, 255, 255), scale=0.6)
    return out


def evidence_path(out_dir, event: dict) -> Path:
    """증거 이미지 파일 경로. 이름은 반드시 blur_ 로 시작해요 (.gitignore가 그 이름만 허용)."""
    return Path(out_dir) / f"blur_{event['event_id']}.jpg"


def make_evidence(events: list[dict], video_path, tracklog_path, frames_path, zone_map: ZoneMap,
                  out_dir, cfg: dict, repo=None) -> int:
    """이벤트마다 확정 프레임을 영상에서 다시 읽어 증거 이미지를 저장하고, event["evidence"]를 채워요.

    E1E2 행은 같은 순간의 E1과 같은 그림이라, 새로 만들지 않고 그 E1의 파일을 가리켜요.
    만든 이미지 수를 돌려줘요.
    """
    out_dir = Path(out_dir)
    targets = [e for e in events if e["type"] != "E1E2"]
    wanted = sorted({e["confirm_frame_idx"] for e in targets})
    if not wanted:
        return 0

    frames = read_frames_at(video_path, wanted)
    dets_at = {idx: dets for idx, _ts, dets in iter_frames(tracklog_path, frames_path) if idx in frames}

    out_dir.mkdir(parents=True, exist_ok=True)
    made = 0
    by_moment: dict[tuple, str] = {}
    for event in targets:
        idx = event["confirm_frame_idx"]
        if idx not in frames:
            continue                                   # 영상에서 그 프레임을 읽지 못함
        image = render_evidence(frames[idx], zone_map, dets_at.get(idx, []), event, cfg)
        path = evidence_path(out_dir, event)
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, int(cfg["jpeg_quality"])])
        event["evidence"] = _relative(path, repo)
        by_moment[(event["track_id"], idx)] = event["evidence"]
        made += 1
    for event in events:
        if event["type"] == "E1E2":
            event["evidence"] = by_moment.get((event["track_id"], event["confirm_frame_idx"]))
    return made


def _relative(path: Path, repo) -> str:
    """저장소 안의 파일이면 저장소 기준 경로로 적어요 (다른 컴퓨터에서도 같은 뜻이 되게)."""
    if repo is not None:
        try:
            return str(path.resolve().relative_to(Path(repo).resolve()))
        except ValueError:
            pass
    return str(path)
