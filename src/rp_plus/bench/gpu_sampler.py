"""측정하는 동안 nvidia-smi로 GPU 상태를 주기적으로 수집해요 (docs/03 2절, docs/05 2절).

수집 항목: GPU 사용률, VRAM, SM 클럭, 온도, 전력.
노트북 GPU는 온도·전원에 따라 속도가 바뀌어서, 처리량이 흔들릴 때
"온도 때문인지"를 이 값으로 확인해요.

확인한 환경 (DECISIONS D-009): WSL2 Ubuntu 24.04, 드라이버 616.92, nvidia-smi 615.71.08 —
아래 6개 항목 모두 값이 나와요.

쓰는 법:

    with GpuSampler(interval_ms=500) as sampler:
        ...측정...
    check_samples(sampler.samples)        # 비었으면 바로 오류
    stats = summarize(sampler.samples)    # 결과 CSV에 넣을 값
"""

from __future__ import annotations

import subprocess
import threading

# 질의 항목. 쉼표를 손으로 쓰지 않고 ",".join으로 붙여서, 쉼표가 빠질 수 없게 해요.
# (수업 2-5에서 쉼표 하나가 빠져 GPU 사용률이 통째로 NaN이 된 적이 있어요.)
QUERY_FIELDS = ("timestamp", "utilization.gpu", "memory.used", "clocks.sm", "temperature.gpu", "power.draw")

# SM 클럭이 처음보다 이만큼(%) 넘게 떨어지면 "온도 제한 의심"으로 표시해요 (docs/05 3절).
THROTTLE_DROP_PCT = 15.0


def build_command(interval_ms: int, device: int) -> list[str]:
    """nvidia-smi 실행 명령. -lms: 정해진 간격(ms)마다 한 줄씩 계속 출력."""
    return [
        "nvidia-smi",
        f"--query-gpu={','.join(QUERY_FIELDS)}",
        "--format=csv,noheader,nounits",
        "-i", str(device),
        "-lms", str(interval_ms),
    ]


def parse_line(line: str) -> dict | None:
    """nvidia-smi 출력 한 줄을 dict로. 모양이 맞지 않는 줄은 None.

    "[N/A]"처럼 숫자가 아닌 값은 None으로 둬요 (WSL에서 일부 항목이 그럴 수 있어요).
    """
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != len(QUERY_FIELDS) or not parts[0]:
        return None
    row: dict = {"timestamp": parts[0]}
    for name, text in zip(QUERY_FIELDS[1:], parts[1:]):
        try:
            row[name] = float(text)
        except ValueError:
            row[name] = None
    if all(row[name] is None for name in QUERY_FIELDS[1:]):
        return None       # 숫자가 하나도 없으면 헤더나 깨진 줄이에요
    return row


def summarize(samples: list[dict]) -> dict:
    """수집값을 결과 CSV의 열 이름(docs/05 6절)으로 요약해요. 값이 없는 항목은 None."""
    util = _values(samples, "utilization.gpu")
    mem = _values(samples, "memory.used")
    clock = _values(samples, "clocks.sm")
    temp = _values(samples, "temperature.gpu")
    power = _values(samples, "power.draw")

    drop_pct = None
    if clock and clock[0] > 0:
        drop_pct = (clock[0] - min(clock)) / clock[0] * 100.0

    return {
        "n_samples": len(samples),
        "gpu_util_mean": _mean(util),
        "gpu_util_max": max(util) if util else None,
        "vram_peak_mb": max(mem) if mem else None,
        "sm_clock_mean": _mean(clock),
        "sm_clock_min": min(clock) if clock else None,
        "sm_clock_drop_pct": drop_pct,
        "throttle_suspected": None if drop_pct is None else drop_pct > THROTTLE_DROP_PCT,
        "temp_max": max(temp) if temp else None,
        "power_mean": _mean(power),
    }


def check_samples(samples: list[dict]) -> None:
    """수집이 제대로 됐는지 측정 직후에 검사해요. 문제가 있으면 RuntimeError.

    측정이 다 끝난 뒤에야 "GPU 값이 비어 있었다"를 알게 되는 일을 막기 위해서예요.
    """
    if not samples:
        raise RuntimeError("GPU 샘플이 한 건도 수집되지 않았어요 (nvidia-smi 실행·질의 문자열 확인)")
    empty = [name for name in QUERY_FIELDS[1:] if not _values(samples, name)]
    if empty:
        raise RuntimeError(f"GPU 샘플에서 계속 비어 있는 항목이 있어요: {', '.join(empty)}")


class GpuSampler:
    """nvidia-smi를 뒤에서 돌리며 출력 줄을 모아요.

    nvidia-smi 프로세스 하나가 -lms 간격으로 계속 출력하고, 스레드 하나가 그 줄을 읽어 쌓아요.
    측정마다 nvidia-smi를 새로 띄우지 않아서 측정 대상에 주는 부담이 작아요.
    """

    def __init__(self, interval_ms: int = 500, device: int = 0):
        self.interval_ms = interval_ms
        self.device = device
        self.samples: list[dict] = []
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        if self.running:
            raise RuntimeError("이미 수집 중이에요")
        self.samples = []
        self._proc = subprocess.Popen(
            build_command(self.interval_ms, self.device),
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self._thread = threading.Thread(target=self._read_loop, args=(self._proc,), daemon=True)
        self._thread.start()

    def stop(self) -> list[dict]:
        """수집을 멈추고 지금까지 모은 샘플을 돌려줘요."""
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        if self._thread is not None:
            self._thread.join(timeout=5)
        return self.samples

    def _read_loop(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            row = parse_line(line)
            if row is not None:
                self.samples.append(row)

    def __enter__(self) -> "GpuSampler":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


# ---------- 내부 도구 ----------

def _values(samples: list[dict], name: str) -> list[float]:
    return [s[name] for s in samples if s.get(name) is not None]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None
