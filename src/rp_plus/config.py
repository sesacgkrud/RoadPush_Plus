"""설정 파일 읽기. 규칙 값은 코드에 박지 않고 configs/ 아래에서 읽어요."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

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
