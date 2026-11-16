"""실행 환경 기록(bench/env.py) 테스트."""

import json
import shutil

import pytest

from rp_plus.bench.env import collect_env, git_state, write_env_json

EXPECTED_KEYS = {
    "timestamp", "config", "power_mode", "git_commit", "git_dirty",
    "gpu_name", "driver", "vram_total_mb", "cuda", "cudnn",
    "torch", "torchvision", "ultralytics", "opencv", "numpy", "python",
    "platform", "cpu",
}


@pytest.fixture(scope="module")
def env():
    return collect_env(config="configs/experiments/B0.yaml", power_mode="Extreme Performance")


def test_env_has_every_key(env):
    assert EXPECTED_KEYS <= set(env)


def test_env_keeps_what_caller_tells_it(env):
    # 성능 모드는 프로그램으로 알아낼 수 없어서, 실험 설정에 적은 값을 그대로 남겨요.
    assert env["config"] == "configs/experiments/B0.yaml"
    assert env["power_mode"] == "Extreme Performance"


def test_env_is_json_serializable(env, tmp_path):
    path = tmp_path / "bench" / "B0.env.json"
    write_env_json(path, env)
    assert json.loads(path.read_text(encoding="utf-8")) == env


def test_library_versions_are_filled(env):
    for name in ("python", "numpy", "opencv"):
        assert env[name]


def test_git_state_in_this_repo():
    commit, dirty = git_state()
    assert commit is None or len(commit) == 40
    assert dirty in (True, False, None)


@pytest.mark.skipif(shutil.which("nvidia-smi") is None, reason="nvidia-smi 없음")
def test_gpu_is_recorded_when_present(env):
    assert env["gpu_name"]
    assert env["driver"]
    assert env["vram_total_mb"] > 0
