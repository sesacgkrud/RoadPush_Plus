"""Stream별 추적기: batch로 탐지한 결과를 Stream마다 따로 둔 ByteTrack에 나눠 넣어요.

이 프로젝트의 핵심 과제예요 (docs/02 2절, DECISIONS D-007 1안).

    model.predict([S01 프레임, S02 프레임, ...])   ← 탐지는 한 번에
        │ 결과를 Stream별로 나눔
        ├─▶ 추적기 S01 ─▶ S01의 Detection 목록
        ├─▶ 추적기 S02 ─▶ S02의 Detection 목록
        └─▶ ...

model.track()은 모델 객체 안에 추적기를 하나만 들고 있어서, 여러 영상을 한 모델로 돌리면
ID가 섞여요. 그래서 추적기를 Stream 수만큼 직접 만들어 관리해요.

수업 밖 기술이고, Ultralytics의 "내부" 클래스를 직접 써요. 버전이 바뀌면 달라질 수 있어요.
확인한 버전: ultralytics 8.4.215 (trackers/byte_tracker.py, trackers/track.py)
- BYTETracker(args): args는 추적기 yaml을 읽은 설정. frame_rate 인자는 없어요 (D-012).
- update(results, img): results는 Boxes를 .cpu().numpy() 한 것.
  반환은 [x1, y1, x2, y2, track_id, score, cls, idx] 배열 (없으면 길이 0).
- 추적 ID는 추적기 객체마다 따로 매겨요 (Stream마다 1번부터).
- 반환 박스는 추적기가 예측한 위치라 화면 밖으로 나갈 수 있어요. model.track()은 이를
  화면 안으로 잘라서 돌려주므로, 여기서도 똑같이 잘라요 (안 자르면 두 경로의 좌표가 달라져요).
버전을 올린 뒤에는 `pytest -m gpu`의 test_batched_path_matches_per_stream_model_track 로 확인해요.
"""

from __future__ import annotations

import numpy as np

from rp_plus.events import Detection


class StreamTrackers:
    """Stream마다 ByteTrack 추적기를 하나씩 들고 있는 묶음."""

    def __init__(self, stream_ids: list[str], tracker_config, class_ids: list[int] | None = None):
        """
        stream_ids:     Stream ID 목록 (예: ["S01", "S02", "S03", "S04"])
        tracker_config: 추적기 설정 yaml 경로 (configs/trackers/bytetrack.yaml)
        class_ids:      추적할 클래스 번호. 주면 그 밖의 탐지는 추적기에 넣기 전에 버려요.
        """
        from ultralytics.utils import YAML, IterableSimpleNamespace

        self._cfg = IterableSimpleNamespace(**YAML.load(str(tracker_config)))
        if self._cfg.tracker_type != "bytetrack":
            raise ValueError(f"bytetrack 설정만 지원해요 (받은 값: {self._cfg.tracker_type})")
        self._class_ids = None if class_ids is None else np.asarray(class_ids)
        self._trackers = {stream_id: self._new_tracker() for stream_id in stream_ids}

    def _new_tracker(self):
        from ultralytics.trackers.byte_tracker import BYTETracker

        return BYTETracker(args=self._cfg)

    def update(self, stream_id: str, result) -> list[Detection]:
        """Stream 하나의 탐지 결과(Ultralytics Results 한 개)를 그 Stream의 추적기에 넣어요.

        추적된 대상을 이벤트 엔진이 받는 Detection 목록으로 돌려줘요.
        새로 나타난 대상은 추적기가 두 번째 프레임에서 확인한 뒤에야 나와요 (첫 프레임은 예외).
        """
        if stream_id not in self._trackers:
            raise KeyError(f"모르는 Stream이에요: {stream_id} (있는 것: {', '.join(self._trackers)})")

        boxes = result.boxes.cpu().numpy()
        if self._class_ids is not None:
            boxes = boxes[np.isin(boxes.cls, self._class_ids)]      # 추적기에 넣기 전에 클래스 거르기

        tracks = self._trackers[stream_id].update(boxes, result.orig_img)
        if len(tracks) == 0:
            return []

        height, width = result.orig_shape
        xyxy = tracks[:, :4].copy()
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, width)             # 화면 안으로 자르기
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, height)
        return [
            Detection(
                track_id=int(row[4]),
                cls_name=result.names[int(row[6])],
                conf=float(row[5]),
                xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
            )
            for row, box in zip(tracks, xyxy)
        ]

    def reset(self) -> None:
        """모든 Stream의 추적기를 새로 만들어요 (반복 측정을 시작할 때)."""
        self._trackers = {stream_id: self._new_tracker() for stream_id in self._trackers}
