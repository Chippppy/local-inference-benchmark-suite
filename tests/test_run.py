"""The whole pipeline, run and report, against a fake server and a fake nvidia-smi."""

import json
import shutil
import socket
import sys
from pathlib import Path

import pytest

from benchmark.config import Paths, load_matrix
from benchmark.report import write_report
from benchmark.runner import Runner, read

ROOT = Path(__file__).resolve().parents[1]
FAKE = ROOT / "tests/fake_llama_server.py"


@pytest.fixture
def project(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "examples", tmp_path / "examples")
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text("intro\n<!-- results:start -->\nold\n<!-- results:end -->\noutro\n")
    gpu_used = tmp_path / "gpu_used"
    gpu_used.write_text("300")
    smi = tmp_path / "bin/nvidia-smi"
    smi.parent.mkdir()
    smi.write_text(f"""#!{sys.executable}
import sys
used = open({str(gpu_used)!r}).read()
print("Fake GPU, 1.0, 32000" if "name" in sys.argv[1] else used)
""")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{smi.parent}:/usr/bin:/bin")
    for name in ("model.gguf", "draft.gguf"):
        (tmp_path / name).write_bytes(b"x")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    model = '''label = "Fake"
family = "fake"
quant = "Q4"
binary = "{fake}"
file = "{here}/model.gguf"
draft = "{here}/draft.gguf"
spec_type = "draft-simple"
draft_max = 4'''
    (tmp_path / "matrix.toml").write_text(f'''
[settings]
port = {port}
repeats = 2
max_tokens = 32
quality_max_tokens = 64
context_max_tokens = 16
context_fill = 0.5
gpu_idle_limit_mib = 1000

[models.good]
{model}

[models.broken]
{model}
args = ["--fail"]

[experiments.speculative]
kind = "speed"
models = ["good", "broken"]
speculative = [false, true]

[experiments.concurrency]
kind = "speed"
models = ["good"]
speculative = [true]
parallel = [4]

[experiments.context]
kind = "context"
models = ["good"]
context = [2048]

[experiments.quantisation]
kind = "speed"
models = ["good"]

[experiments.quality]
kind = "quality"
models = ["good"]
parallel = [4]
''')
    (tmp_path / "paths.toml").write_text(f'fake = "{FAKE}"\nhere = "{tmp_path}"\n')
    settings, cases = load_matrix(tmp_path / "matrix.toml")
    runner = Runner(settings, Paths(tmp_path / "paths.toml"), tmp_path, tmp_path / "results/runs/r1",
                    tmp_path / "results/work/r1")
    return tmp_path, runner, cases, gpu_used


def test_run_records_results_failures_and_a_report(project):
    root, runner, cases, _ = project
    runner.run(cases)
    status = {r["case"]: r["status"] for r in read(runner.out / "cases.csv")}
    assert [s for c, s in status.items() if "broken" in c] == ["failed", "failed"]
    assert all(s == "ok" for c, s in status.items() if "broken" not in c)

    requests = read(runner.out / "requests.csv")
    speed = [r for r in requests if r["case"] == "speculative.good.spec.p1.c8192"]
    assert len(speed) == 2 * 10  # repeats x prompts
    assert {r["output_tokens"] for r in speed} == {"20"}
    loaded = [r for r in requests if r["case"].startswith("concurrency")]
    assert len(loaded) == 2 * 10 * 4
    quality = read(runner.out / "quality.csv")
    assert len(quality) == 100

    published = (runner.out / "run.json").read_text()
    assert "{here}" in published and str(root) not in published

    write_report(runner.out, root)
    report = (root / "docs/results.md").read_text()
    assert "2.00×" in report and "70%" in report
    assert "Cases that did not run" in report
    readme = (root / "README.md").read_text()
    assert readme.startswith("intro") and readme.endswith("outro\n") and "old" not in readme
    assert (root / "results/plots/quality.png").stat().st_size > 1000


def test_resume_skips_finished_cases_and_replaces_failed_ones(project):
    _, runner, cases, _ = project
    some = [c for c in cases if c.experiment == "speculative"]
    runner.run(some)
    before = read(runner.out / "requests.csv")
    rerun = runner.run(some)
    assert [r["status"] for r in rerun] == ["failed", "failed"]
    assert read(runner.out / "requests.csv") == before
    assert len(read(runner.out / "cases.csv")) == len(some)


def test_resume_keeps_the_first_sessions_conditions_and_reports_changes(project):
    root, runner, cases, _ = project
    some = [c for c in cases if c.experiment == "speculative"]
    runner.run(some)
    first = json.loads((runner.out / "run.json").read_text())
    write_report(runner.out, root)
    assert "Resumed" not in (root / "docs/results.md").read_text()

    runner.run(some)
    write_report(runner.out, root)
    assert "Resumed 1 time, with the same code, hardware and settings." in (root / "docs/results.md").read_text()

    smi = root / "bin/nvidia-smi"
    smi.write_text(smi.read_text().replace("Fake GPU, 1.0,", "Fake GPU, 2.0,"))
    runner.settings["max_tokens"] = 16
    (root / "model.gguf").write_bytes(b"different")
    runner.run(some)
    after = json.loads((runner.out / "run.json").read_text())
    for key in ("started", "git_commit", "hardware", "settings", "models"):
        assert after[key] == first[key], key
    done = next(c.id for c in some if "good" in c.id and "nospec" not in c.id)
    assert after["server_commands"][done] == first["server_commands"][done]
    write_report(runner.out, root)
    assert ("Resumed 2 times. These changed between sessions: hardware, models, settings."
            in (root / "docs/results.md").read_text())


def test_refuses_to_start_while_the_gpu_is_busy(project):
    _, runner, cases, gpu_used = project
    gpu_used.write_text("9000")
    with pytest.raises(SystemExit, match="Free the GPU"):
        runner.run(cases)


def test_refuses_to_use_a_port_that_is_serving(project):
    root, runner, cases, _ = project
    from benchmark.server import start_server, stop_server, wait_healthy

    other = start_server([str(FAKE), "--port", str(runner.settings["port"])])
    try:
        wait_healthy(other, runner.url, "unnamed", 20)
        with pytest.raises(SystemExit, match="already listening"):
            runner.run(cases)
        assert other.poll() is None  # left running
    finally:
        stop_server(other)
