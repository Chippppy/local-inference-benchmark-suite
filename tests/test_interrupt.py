"""Stopping a run, by Ctrl+C or a plain kill, must not leave a server holding the GPU."""

import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from benchmark.server import port_is_free

ROOT = Path(__file__).resolve().parents[1]
FAKE = ROOT / "tests/fake_llama_server.py"


def wait_for(condition, timeout=20.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.1)


@pytest.mark.parametrize("sent", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_the_server_stops_with_the_run(tmp_path, sent):
    shutil.copytree(ROOT / "examples", tmp_path / "examples")
    (tmp_path / "config").mkdir()
    for name in ("nvidia-smi", "llama-server"):
        script = tmp_path / name
        body = ("import sys\nprint('Fake, 1.0, 32000' if 'name' in sys.argv[1] else '300')\n" if name == "nvidia-smi"
                else f"import runpy\nrunpy.run_path({str(FAKE)!r}, run_name='__main__')\n")
        script.write_text(f"#!{sys.executable}\n{body}")
        script.chmod(0o755)
    (tmp_path / "model.gguf").write_bytes(b"x")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    (tmp_path / "config/matrix.toml").write_text(f'''
[settings]
port = {port}
repeats = 1
max_tokens = 8
quality_max_tokens = 8
context_max_tokens = 8
context_fill = 0.5
gpu_idle_limit_mib = 1000
[models.m]
label = "M"
family = "f"
quant = "q"
binary = "{{here}}/llama-server"
file = "{{here}}/model.gguf"
draft = "{{here}}/model.gguf"
spec_type = "draft-simple"
draft_max = 1
args = ["--slow"]
[experiments.speculative]
kind = "speed"
models = ["m"]
''')
    (tmp_path / "config/paths.local.toml").write_text(f'here = "{tmp_path}"\n')
    environment = {**os.environ, "PATH": f"{tmp_path}:/usr/bin:/bin", "PYTHONPATH": str(ROOT / "src")}
    run = subprocess.Popen([sys.executable, "-m", "benchmark", "run", "--root", str(tmp_path), "--run-id", "r"],
                           env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        wait_for(lambda: not port_is_free(port))
        time.sleep(1.0)  # inside a slow request
        run.send_signal(sent)
        wait_for(lambda: run.poll() is not None, 60)
        wait_for(lambda: port_is_free(port), 10)
        assert run.returncode != 0
    finally:
        if run.poll() is None:
            run.kill()
        subprocess.run(["pkill", "-f", "--", f"--port {port}"], check=False)
