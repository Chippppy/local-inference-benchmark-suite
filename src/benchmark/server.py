"""llama-server lifecycle and GPU memory sampling."""

from __future__ import annotations

import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx


def stop_cleanly_on_signals() -> None:
    """Turn termination signals into SystemExit, so that servers are stopped on the way out."""
    def leave(signum, frame):
        sys.exit(128 + signum)

    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), leave)


def start_server(command: list[str], log_path: Path | None = None) -> subprocess.Popen:
    output = open(log_path, "w") if log_path else subprocess.DEVNULL
    try:
        return subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
    finally:
        if log_path:
            output.close()


def port_is_free(port: int) -> bool:
    """Whether nothing is listening. Binding is the only test a slow or silent server cannot pass."""
    with socket.socket() as probe:
        # Allows reuse of a port in TIME_WAIT, but not of one with a listener.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def new_alias() -> str:
    """A one-off model name, used to confirm which server is answering."""
    return f"run-{secrets.token_hex(8)}"


def wait_healthy(process: subprocess.Popen, base_url: str, alias: str, timeout_s: float = 600.0) -> float:
    """Seconds until the started server reports ok. Raises if it exits, times out or is not the one answering."""
    start = time.monotonic()
    # trust_env=False: a proxy setting must never route these local requests elsewhere.
    with httpx.Client(base_url=base_url, timeout=2.0, trust_env=False) as client:
        while time.monotonic() - start < timeout_s:
            if process.poll() is not None:
                raise RuntimeError(f"server exited with code {process.returncode}")
            try:
                healthy = client.get("/health").json().get("status") == "ok"
                served = [m.get("id") for m in client.get("/v1/models").json()["data"]] if healthy else []
            except (httpx.HTTPError, ValueError, LookupError, AttributeError, TypeError):
                healthy = False
            if healthy:
                if alias not in served:
                    raise RuntimeError("another server is answering on the port")
                if process.poll() is not None:
                    raise RuntimeError(f"server exited with code {process.returncode}")
                return time.monotonic() - start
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
