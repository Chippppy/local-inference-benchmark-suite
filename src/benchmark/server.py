"""llama-server lifecycle and GPU memory sampling."""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path

import httpx


def start_server(command: list[str], log_path: Path | None = None) -> subprocess.Popen:
    output = open(log_path, "w") if log_path else subprocess.DEVNULL
    try:
        return subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
    finally:
        if log_path:
            output.close()


def wait_healthy(process: subprocess.Popen, base_url: str, timeout_s: float = 600.0) -> float:
    """Seconds until /health reports ok. Raises if the server exits or times out."""
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with code {process.returncode}")
        try:
            if httpx.get(f"{base_url}/health", timeout=2.0).json().get("status") == "ok":
                return time.monotonic() - start
        except (httpx.HTTPError, ValueError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"server not healthy after {timeout_s:.0f}s")


def stop_server(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def nvidia_smi(fields: str) -> list[str]:
    result = subprocess.run(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=10,
    )
    return [value.strip() for value in result.stdout.splitlines()[0].split(",")]


def gpu_memory_mib() -> int:
    return int(nvidia_smi("memory.used")[0])


class MemoryPeak:
    """Samples GPU memory in the background and keeps the highest value."""

    def __init__(self, read=gpu_memory_mib, interval_s: float = 0.2):
        self.read, self.interval_s, self.peak = read, interval_s, 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        self.peak = max(self.peak, self.read())

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self._sample()
            except (OSError, subprocess.SubprocessError, ValueError):
                pass

    def __enter__(self) -> MemoryPeak:
        self._sample()  # fails loudly if the GPU cannot be queried at all
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        if exc[0] is None:
            self._sample()
