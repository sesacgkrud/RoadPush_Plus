"""설정 파일 읽기. 규칙 값은 코드에 박지 않고 configs/ 아래에서 읽어요."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml


# ---------- streams.yaml (docs/02 4.1절) ----------

@dataclass(frozen=True)
class StreamSpec:
    """영상(Stream) 하나의 설정."""

    id: str
    path: str                      # 영상 파일 경로 (저장소 기준)
    source_fps: float | None       # 적어 둔 원본 fps. 실제 값은 영상에서 읽어 확인해요
    clip: tuple[float, float]      # 사용할 구간 (시작 초, 끝 초)
    split_at: float                # 이 시각 전 = 조정 구간, 이후 = 평가 구간

    def split_of(self, ts: float) -> str | None:
        """시각이 속한 구간: "tune"(조정) / "eval"(평가) / None(사용 구간 밖).

        규칙 값은 조정 구간에서만 고르고, 평가 구간은 점수를 보고하는 데만 써요 (docs/06 1절).
        """
        start, end = self.clip
        if not start <= ts < end:
            return None
        return "tune" if ts < self.split_at else "eval"


@dataclass(frozen=True)
class StreamsConfig:
    analysis_fps: float
    streams: dict[str, StreamSpec]

    def get(self, stream_id: str) -> StreamSpec:
        if stream_id not in self.streams:
            raise KeyError(f"streams.yaml에 {stream_id}가 없어요 (있는 것: {', '.join(self.streams) or '없음'})")
        return self.streams[stream_id]


def load_streams(path) -> StreamsConfig:
    """configs/streams.yaml 을 읽어요. 구간 설정이 이상하면 바로 알려 줘요."""
    with Path(path).open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    streams: dict[str, StreamSpec] = {}
    for item in raw.get("streams") or []:
        stream_id = item["id"]
        if stream_id in streams:
            raise ValueError(f"{path}: stream id가 두 번 나와요: {stream_id}")
        start, end = (float(v) for v in item["clip"])
        split_at = float(item["split_at"])
        if not start < end:
            raise ValueError(f"{path}: {stream_id}의 clip은 [시작, 끝]이고 시작 < 끝이어야 해요")
        if not start < split_at < end:
            raise ValueError(f"{path}: {stream_id}의 split_at({split_at})은 clip({start}~{end}) 안에 있어야 해요")
        source_fps = item.get("source_fps")
        streams[stream_id] = StreamSpec(
            id=stream_id, path=str(item["path"]),
            source_fps=None if source_fps is None else float(source_fps),
            clip=(start, end), split_at=split_at,
        )
    return StreamsConfig(analysis_fps=float(raw["analysis_fps"]), streams=streams)


# ---------- 실험 설정 configs/experiments/*.yaml (docs/05 5절) ----------

@dataclass(frozen=True)
class ExperimentConfig:
    """성능 실험 하나의 설정. 실험 하나 = 파일 하나."""

    run_id: str
    pipeline: str                  # "baseline" | "batched"
    streams: tuple[str, ...]
    analysis_fps: float
    measure_sec: float             # Stream마다 clip 앞부분에서 이만큼만 써요
    warmup_batches: int            # 처음 이만큼의 batch는 측정에서 빼요
    repeats: int
    model: str
    imgsz: int
    half: bool
    batch_size: int
    classes: tuple[int, ...]
    tracker: str                   # 추적기 설정 yaml 경로 (저장소 기준)
    events_enabled: bool           # 끄면 탐지·추적 속도만 측정
    cooldown_sec: float            # 반복 사이 쉬는 시간 (노트북 온도 관리)
    conf: float = 0.1
    device: int | str = 0
    max_wait_ms: float = 20.0      # Batch Builder가 묶음을 기다리는 최대 시간
    queue_maxsize: int = 64
    save_video: bool = False
    engine: str = "pytorch"        # "pytorch" | "tensorrt"
    power_mode: str | None = None  # 측정 전 체크리스트에서 확인한 성능 모드 이름


_EXPERIMENT_REQUIRED = ("run_id", "pipeline", "streams", "analysis_fps", "measure_sec", "warmup_batches",
                        "repeats", "model", "imgsz", "half", "batch_size", "classes", "tracker",
                        "events_enabled", "cooldown_sec")


def load_experiment(path) -> ExperimentConfig:
    """실험 설정 파일을 읽어요. 빠진 키나 모르는 키가 있으면 바로 알려 줘요."""
    with Path(path).open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    missing = [key for key in _EXPERIMENT_REQUIRED if key not in raw]
    if missing:
        raise ValueError(f"{path}: 실험 설정이 빠졌어요: {', '.join(missing)}")
    unknown = sorted(set(raw) - set(ExperimentConfig.__dataclass_fields__))
    if unknown:
        raise ValueError(f"{path}: 모르는 설정이에요 (오타일 수 있어요): {', '.join(unknown)}")
    if raw["pipeline"] not in ("baseline", "batched"):
        raise ValueError(f"{path}: pipeline은 baseline 또는 batched여야 해요 (받은 값: {raw['pipeline']!r})")
    # 설정 파일에 적을 수는 있지만 파이프라인이 아직 처리하지 못하는 값: 조용히 무시하지 않고 멈춰요.
    # (적어 놓은 대로 돌았다고 믿고 결과를 기록하는 일을 막기 위해서예요.)
    if raw.get("engine", "pytorch") != "pytorch":
        raise ValueError(f"{path}: engine: {raw['engine']}는 아직 지원하지 않아요 (지금은 pytorch만, TensorRT는 X5a에서 추가)")
    if raw.get("save_video", False):
        raise ValueError(f"{path}: save_video: true는 아직 지원하지 않아요 (결과 영상은 M4-9에서 추가)")
    tracker = str(raw["tracker"])
    if not tracker.endswith((".yaml", ".yml")):
        tracker = f"configs/trackers/{tracker}.yaml"      # "bytetrack"처럼 이름만 적어도 돼요
    values = dict(raw, streams=tuple(raw["streams"]), classes=tuple(raw["classes"]), tracker=tracker)
    return ExperimentConfig(**values)


# ---------- events.yaml ----------

# configs/events.yaml 에 반드시 있어야 하는 키 (docs/04 3절).
REQUIRED_EVENT_KEYS = (
    "margin_px",
    "min_conf",
    "min_track_age_sec",
    "lost_sec",
    "e1_confirm_sec",
    "e1_end_sec",
    "e1_cooldown_sec",
    "e2_dwell_sec",
    "e2_end_gap_sec",
    "link_max_dist_px",
    "c1_margin_px",
    "c1_reverse_ignore_sec",
)


def load_event_params(path) -> dict:
    """이벤트 규칙 값(events.yaml)을 dict로 읽어요. 빠진 키가 있으면 바로 알려 줘요."""
    with Path(path).open(encoding="utf-8") as f:
        params = yaml.safe_load(f) or {}
    missing = [key for key in REQUIRED_EVENT_KEYS if key not in params]
    if missing:
        raise ValueError(f"{path}: 규칙 값이 빠졌어요: {', '.join(missing)}")
    return params


def params_id(params: dict) -> str:
    """규칙 값 묶음의 짧은 지문(해시 앞 8자).

    이벤트마다 이 값을 같이 적어 두면, 나중에 "이 결과가 어떤 규칙 값으로 나왔는지" 추적할 수 있어요.
    키 순서가 달라도 값이 같으면 같은 지문이 나와요.
    """
    canonical = json.dumps(params, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:8]
