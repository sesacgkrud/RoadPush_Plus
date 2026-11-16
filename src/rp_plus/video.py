"""영상 정보 읽기, stride 계산, 분석할 프레임만 골라 읽기 (docs/02 4.1절).

용어:
- source_fps   : 원본 영상의 초당 프레임 수 (예: 30)
- analysis_fps : 분석 목표 (Stream당 10)
- stride       : 몇 장마다 한 장을 분석하는지 (30fps → 3)
- frame_idx    : 원본 영상 기준 프레임 번호 (0부터)
- media_ts     : 영상 안 시각(초) = frame_idx / source_fps

이 모듈은 GPU·Ultralytics를 쓰지 않아요.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    path: str
    fps: float
    width: int
    height: int
    frame_count: int      # 컨테이너가 알려 주는 값. 일부 영상에서는 실제와 조금 다를 수 있어요

    @property
    def duration_sec(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


def probe(path) -> VideoInfo:
    """영상 파일의 fps, 해상도, 프레임 수를 읽어요."""
    cap = _open(path)
    try:
        return VideoInfo(
            path=str(path),
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


def compute_stride(source_fps: float, analysis_fps: float) -> int:
    """stride = round(source_fps / analysis_fps), 최소 1 (docs/02 4.1절)."""
    return max(1, round(source_fps / analysis_fps))


def analysis_fps_actual(source_fps: float, stride: int) -> float:
    """실제 분석 FPS. 25fps처럼 딱 나누어떨어지지 않는 영상은 목표(10)와 달라서 결과에 같이 기록해요."""
    return source_fps / stride


def media_ts(frame_idx: int, source_fps: float) -> float:
    """영상 안 시각(초)."""
    return frame_idx / source_fps


def iter_analysis_frames(path, stride: int, clip: tuple[float, float] | None = None,
                         ) -> Iterator[tuple[int, float, np.ndarray]]:
    """분석할 프레임만 (frame_idx, media_ts, 이미지)로 하나씩 돌려줘요.

    clip = (시작 초, 끝 초). 시작 시각의 프레임부터 stride 간격으로 고르고, 끝 시각 전까지 읽어요.

    건너뛰는 프레임은 grab()으로 넘겨요. grab은 "다음 프레임으로 넘어가기만" 하고
    이미지를 풀어서 만들지는 않아서 read()보다 빨라요. 고른 프레임만 retrieve()로 꺼내요.
    clip 시작까지도 순서대로 넘겨요. 위치를 바로 옮기는 방법(seek)은 영상 형식에 따라
    몇 프레임 어긋날 수 있어서, 프레임 번호가 정확해야 하는 여기서는 쓰지 않아요.
    """
    cap = _open(path)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        start_frame, end_frame = 0, None
        if clip is not None:
            start_frame = int(np.ceil(clip[0] * fps - 1e-9))
            end_frame = int(np.ceil(clip[1] * fps - 1e-9))     # 이 프레임 전까지

        frame_idx = 0
        while end_frame is None or frame_idx < end_frame:
            if not cap.grab():
                break                                          # 영상 끝
            if frame_idx >= start_frame and (frame_idx - start_frame) % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield frame_idx, media_ts(frame_idx, fps), frame
            frame_idx += 1
    finally:
        cap.release()


def read_frames_at(path, frame_indices) -> dict[int, np.ndarray]:
    """정해진 프레임 번호의 이미지만 꺼내 {frame_idx: 이미지}로 돌려줘요 (증거 이미지용).

    영상 끝을 넘어선 번호는 결과에 없어요.
    위치를 바로 옮기는 방법(cap.set) 대신 처음부터 grab()으로 넘기며 찾아요.
    조금 느리지만, 탐지 박스와 프레임이 한 장이라도 어긋나면 증거 이미지가 틀리기 때문이에요.
    """
    return dict(iter_frames_at(path, frame_indices))


def iter_frames_at(path, frame_indices) -> Iterator[tuple[int, np.ndarray]]:
    """정해진 프레임 번호의 이미지를 번호 순서대로 하나씩 (frame_idx, 이미지)로 돌려줘요.

    read_frames_at과 같지만 한 장씩 넘겨줘서, 결과 영상처럼 프레임이 많을 때 메모리를 아껴요.
    """
    wanted = sorted(set(int(i) for i in frame_indices))
    if not wanted:
        return
    cap = _open(path)
    try:
        frame_idx = 0
        for target in wanted:
            while frame_idx <= target:
                if not cap.grab():
                    return
                frame_idx += 1
            ok, frame = cap.retrieve()       # 방금 grab한 프레임 = target
            if ok:
                yield target, frame
    finally:
        cap.release()


def _open(path) -> cv2.VideoCapture:
    if not Path(path).is_file():
        raise FileNotFoundError(f"영상 파일이 없어요: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise OSError(f"영상을 열 수 없어요: {path}")
    return cap
