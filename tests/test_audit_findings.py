"""Regression tests for defects found in the November 2026 audit."""

import json
import sys
import tomllib
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from benchmark.client import BenchmarkClient  # noqa: E402
from benchmark.runner import start_server, stop_server  # noqa: E402


def generate_from(chunks):
    """Run BenchmarkClient.generate against a canned server-sent event stream."""

    class Response:
        def raise_for_status(self):
            pass

        def iter_lines(self):
            return [f"data: {json.dumps(c)}" for c in chunks] + ["data: [DONE]"]

    class Transport:
        @contextmanager
        def stream(self, *args, **kwargs):
            yield Response()

    client = BenchmarkClient()
    client.client = Transport()
    return client.generate("prompt")


def test_token_count_comes_from_server_usage_not_word_count():
    result = generate_from(
        [
            {"choices": [{"delta": {"content": "two words"}}]},
            {"choices": [], "usage": {"completion_tokens": 7}},
        ]
    )
    assert result["output_tokens"] == 7


def test_role_only_chunk_does_not_count_as_first_token():
    result = generate_from([{"choices": [{"delta": {"role": "assistant"}}]}])
    assert result["ttft_ms"] is None


def test_start_server_runs_the_command_it_is_given(tmp_path):
    marker = tmp_path / "started"
    code = f"import pathlib; pathlib.Path({str(marker)!r}).touch()"
    process = start_server([sys.executable, "-c", code])
    process.wait(timeout=10)
    stop_server(process)
    assert marker.exists()


def test_declared_dependencies_are_installable_from_pypi():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    # llm-server-ctl is a local command-line tool, not a PyPI package.
    assert not [d for d in project["dependencies"] if d.startswith("llm-server-ctl")]


def test_raw_results_contain_no_synthetic_data():
    assert not (ROOT / "results/raw/sample_results.csv").exists()
