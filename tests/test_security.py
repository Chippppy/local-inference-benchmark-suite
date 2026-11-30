"""Safeguards around the local server the benchmark starts."""

import csv
import json
import socket
from pathlib import Path

import pytest

from benchmark.client import BenchmarkClient
from benchmark.runner import QUALITY_FIELDS, append, append_answers
from benchmark.server import new_alias, port_is_free, start_server, stop_server, wait_healthy

FAKE = Path(__file__).parent / "fake_llama_server.py"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_a_silent_listener_still_counts_as_busy():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        assert not port_is_free(port)  # it would never answer an HTTP health check
    assert port_is_free(port)


def test_a_different_server_on_the_port_is_rejected():
    port, alias = free_port(), new_alias()
    other = start_server([str(FAKE), "--port", str(port), "--alias", "someone-else"])
    mine = start_server(["sleep", "30"])  # our server, which never gets the port
    try:
        with pytest.raises(RuntimeError, match="another server"):
            wait_healthy(mine, f"http://127.0.0.1:{port}", alias, 20)
    finally:
        stop_server(mine)
        stop_server(other)


def test_proxy_settings_are_ignored_for_the_local_server(monkeypatch):
    port, alias = free_port(), new_alias()
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, "http://192.0.2.1:9")  # an address that goes nowhere
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    server = start_server([str(FAKE), "--port", str(port), "--alias", alias])
    try:
        wait_healthy(server, f"http://127.0.0.1:{port}", alias, 20)
        client = BenchmarkClient(f"http://127.0.0.1:{port}", timeout=5)
        assert client.generate("hello")["output_tokens"] == 20
        client.close()
    finally:
        stop_server(server)


def test_model_text_never_reaches_a_csv(tmp_path):
    hostile = '=HYPERLINK("http://example.com","x")'
    row = {"case": "c", "question_id": "q", "output_text": hostile, "correct": 0}
    append(tmp_path / "quality.csv", QUALITY_FIELDS, [row])
    append_answers(tmp_path / "answers.jsonl", [row])
    with (tmp_path / "quality.csv").open() as handle:
        assert all(hostile not in value for line in csv.reader(handle) for value in line)
    assert json.loads((tmp_path / "answers.jsonl").read_text())["output_text"] == hostile
