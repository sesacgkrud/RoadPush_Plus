"""실행 환경 기록 (docs/05 3절: 각 실행마다 환경 JSON을 같이 저장).

"이 숫자가 어떤 조건에서 나왔는지"를 결과 옆에 남겨요:
GPU 이름·드라이버, 라이브러리 버전, git commit, 설정 파일, 성능 모드.

이 모듈을 import하는 것만으로는 torch가 불리지 않아요 (이벤트 엔진 쪽에서도 git_state를 써요).
"""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def git_state() -> tuple[str | None, bool | None]:
    """지금 코드의 git commit과, 커밋하지 않은 변경이 있는지. git을 못 쓰면 (None, None)."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                                text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True,
                                text=True, check=True).stdout
        return commit, bool(status.strip())
    except (OSError, subprocess.CalledProcessError):
        return None, None


def collect_env(config: str | None = None, power_mode: str | None = None, device: int = 0) -> dict:
    """실행 환경을 dict로 모아요.

    config:     실험 설정 파일 이름
    power_mode: 성능 모드 이름 (예: "Extreme Performance"). MSI Center의 설정은 프로그램으로
                읽을 수 없어서, 측정 전 체크리스트(docs/03 2절)에서 확인한 값을 설정 파일에 적어 넘겨요.
    """
    commit, dirty = git_state()
    gpu = _query_gpu(device)
    cuda, cudnn = _torch_cuda_versions()
    return {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "config": config,
        "power_mode": power_mode,
        "git_commit": commit,
        "git_dirty": dirty,
        "gpu_name": gpu.get("name"),
        "driver": gpu.get("driver_version"),
        "vram_total_mb": gpu.get("memory.total"),
        "cuda": cuda,
        "cudnn": cudnn,
        "torch": _version("torch"),
        "torchvision": _version("torchvision"),
        "ultralytics": _version("ultralytics"),
        "opencv": _version("opencv-python"),
        "numpy": _version("numpy"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": _cpu_name(),
    }


def write_env_json(path, env: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(env, f, ensure_ascii=False, indent=2)


# ---------- 내부 도구 ----------

def _version(package: str) -> str | None:
    """설치된 패키지 버전. 패키지를 import하지 않고 설치 정보만 읽어서 빨라요."""
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _query_gpu(device: int) -> dict:
    """nvidia-smi로 GPU 이름·드라이버·전체 VRAM을 읽어요. 못 읽으면 빈 dict."""
    fields = ("name", "driver_version", "memory.total")
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits", "-i", str(device)],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return {}
    parts = [p.strip() for p in out.splitlines()[0].split(",")] if out else []
    if len(parts) != len(fields):
        return {}
    info: dict = dict(zip(fields, parts))
    try:
        info["memory.total"] = float(info["memory.total"])
    except ValueError:
        info["memory.total"] = None
    return info


def _torch_cuda_versions() -> tuple[str | None, str | None]:
    """torch가 쓰는 CUDA·cuDNN 버전. torch가 없거나 CUDA 빌드가 아니면 None."""
    try:
        import torch
    except ImportError:
        return None, None
    cudnn = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    return torch.version.cuda, str(cudnn) if cudnn is not None else None


def _cpu_name() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None
