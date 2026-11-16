"""설정 읽기 테스트."""

from pathlib import Path

import pytest

from rp_plus.config import REQUIRED_EVENT_KEYS, load_event_params, params_id

REPO = Path(__file__).resolve().parents[1]


def test_repo_events_yaml_has_every_required_key():
    params = load_event_params(REPO / "configs" / "events.yaml")
    assert set(REQUIRED_EVENT_KEYS) <= set(params)


def test_missing_key_is_reported(tmp_path):
    path = tmp_path / "events.yaml"
    path.write_text("margin_px: 8\n", encoding="utf-8")
    with pytest.raises(ValueError, match="e1_confirm_sec"):
        load_event_params(path)


def test_params_id_changes_when_a_value_changes(params):
    changed = dict(params, e1_confirm_sec=0.7)
    assert params_id(params) != params_id(changed)
    assert params_id(params) == params_id(dict(reversed(list(params.items()))))  # 순서는 상관없음
