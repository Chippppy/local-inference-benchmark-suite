"""The published numbers must follow from the committed run data."""

import json
import re
import shutil
from pathlib import Path
from statistics import median

import pytest

from benchmark.report import Run, write_report
from benchmark.scoring import is_correct

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "results/runs/main-1"
RUN = Run(DIRECTORY)
README = " ".join((ROOT / "README.md").read_text().split())
MODELS = ["muse", "qwen-q6", "inkling"]


def case(experiment, model, spec=True, parallel=1, context=8192):
    name = f"{experiment}.{model}.{'spec' if spec else 'nospec'}.p{parallel}.c{context}"
    assert RUN.cases[name]["status"] == "ok"
    return name


def speed(experiment, model, spec=True, category=None):
    return median(RUN.per_repeat(case(experiment, model, spec), "tps", category))


def total(model, spec, parallel):
    experiment = "speculative" if parallel == 1 else "concurrency"
    rows = RUN.batches[case(experiment, model, spec, parallel)]
    return median(float(r["aggregate_tps"]) for r in rows)


def gib(name):
    return int(RUN.cases[name]["peak_mib"]) / 1024


def says(text):
    assert " ".join(text.split()) in README, text


def test_speculative_speed_up_and_memory():
    gains = [speed("speculative", m) / speed("speculative", m, False) for m in MODELS]
    says(f"{gains[0]:.2f}× faster on Muse Glimmer, {gains[1]:.2f}× on Qwen and {gains[2]:.2f}× on Inkling")
    extra = [gib(case("speculative", m)) - gib(case("speculative", m, False)) for m in MODELS]
    says(f"for {min(extra):.1f} to {max(extra):.1f} GiB more memory")


@pytest.mark.parametrize("category, label", [("reasoning", "Reasoning prompts gained"), ("chat", "chat prompts only")])
def test_gain_by_prompt_type(category, label):
    gains = [speed("speculative", m, True, category) / speed("speculative", m, False, category) for m in MODELS]
    says(f"{label} {min(gains):.1f}× to {max(gains):.1f}×")


def test_concurrency():
    scaling = [total(m, s, 4) / total(m, s, 1) for m in MODELS for s in (False, True)]
    says(f"({min(scaling):.1f}× to {max(scaling):.1f}×)")
    drafting = [total(m, True, 4) / total(m, False, 4) for m in MODELS]
    says(f"under load, but by less: {min(drafting):.1f}× to {max(drafting):.1f}×")
    for model in MODELS:
        for spec in (False, True):
            one = case("speculative", model, spec)
            four = case("concurrency", model, spec, 4)
            assert median(RUN.per_repeat(four, "tps")) < median(RUN.per_repeat(one, "tps"))
            assert median(RUN.per_repeat(four, "ttft_ms")) > median(RUN.per_repeat(one, "ttft_ms"))
    fast = [total(m, True, 4) for m in ("muse", "qwen-q6")]
    says(f"About {min(fast):.0f} to {max(fast):.0f} tokens/s in total")


def correct(experiment, model, spec=True):
    return sum(int(r["correct"]) for r in RUN.quality[case(experiment, model, spec, 4)])


def test_quantisation():
    gains = [speed("quantisation", "qwen-q4", s) / speed("quantisation", "qwen-q6", s) - 1 for s in (False, True)]
    says(f"ran {min(gains):.0%} to {max(gains):.0%} faster")
    saved = gib(case("quantisation", "qwen-q6")) - gib(case("quantisation", "qwen-q4"))
    says(f"in {saved:.1f} GiB less memory")
    says(f"scored {correct('quality', 'qwen-q4')} against {correct('quality', 'qwen-q6')}")


def test_long_prompts():
    seconds = [median(RUN.per_repeat(case("context", m, True, 1, 32768), "ttft_ms")) / 1000 for m in MODELS]
    says(f"took {seconds[0]:.1f} s on Muse Glimmer, {seconds[1]:.1f} s on Qwen and {seconds[2]:.1f} s on Inkling")
    for context in (8192, 16384, 32768):
        assert median(RUN.per_repeat(case("context", "muse", True, 1, context), "prompt_tps")) >= 3440


def test_recommendation_table():
    q4 = case("quantisation", "qwen-q4")
    says(f"{speed('quantisation', 'qwen-q4'):.0f} tokens/s, {gib(q4):.1f} GiB")
    small = [gib(case("speculative", "muse", False)), gib(case("quantisation", "qwen-q4", False))]
    says(f"{min(small):.1f} to {max(small):.1f} GiB")


def test_accuracy_claims():
    scores = [correct("quality", m) for m in ("muse", "qwen-q4", "qwen-q5", "qwen-q6", "inkling")]
    says(f"All models scored {min(scores)} to {max(scores)} out of 100")
    answers = {(a["case"], a["question_id"]): a["output_text"]
               for a in map(json.loads, (DIRECTORY / "answers.jsonl").read_text().splitlines())}
    rows = [r for case_rows in RUN.quality.values() for r in case_rows]
    assert len(rows) == len(answers) == 600
    for row in rows:  # every verdict can be reproduced from the stored text
        assert int(is_correct(answers[row["case"], row["question_id"]], row["gold"])) == int(row["correct"])
    for number in ("0306", "0823", "0962", "1048"):
        wrong = sum(r["correct"] == "0" for r in rows if r["question_id"].endswith(number))
        assert wrong >= 4, number
    on, off = case("quality", "qwen-q6", True, 4), case("quality_nospec", "qwen-q6", False, 4)
    verdicts = lambda name: {r["question_id"]: r["correct"] for r in RUN.quality[name]}  # noqa: E731
    assert verdicts(on) == verdicts(off)
    same = sum(answers[on, q] == answers[off, q] for q in verdicts(on))
    says(f"only {same} answers were word-for-word identical")


def test_report_regenerates_exactly(tmp_path):
    shutil.copytree(DIRECTORY, tmp_path / "results/runs/main-1")
    (tmp_path / "docs").mkdir()
    shutil.copy(ROOT / "README.md", tmp_path / "README.md")
    write_report(tmp_path / "results/runs/main-1", tmp_path)
    for name in ("README.md", "docs/results.md"):
        assert (tmp_path / name).read_text() == (ROOT / name).read_text(), name


def test_run_is_complete_and_clean():
    meta = json.loads((DIRECTORY / "run.json").read_text())
    assert len(RUN.cases) == 33 and all(c["status"] == "ok" for c in RUN.cases.values())
    assert meta["git_uncommitted_changes"] is False
    for path in DIRECTORY.iterdir():
        assert not re.search(r"/home/|/Users/", path.read_text()), path.name


def test_every_figure_in_the_write_up_appears_in_the_published_results():
    post = (ROOT / "docs/blog/LocalInferenceBenchmark-Post.html").read_text()
    body = post.split('<div class="post-body container">')[1].split("</article>")[0]
    text = re.sub(r"<[^>]+>", " ", body)
    published = (ROOT / "README.md").read_text() + (ROOT / "docs/results.md").read_text()
    # Settings described in the method, not results.
    method = {"33", "100", "3.8", "5090"}
    figures = set(re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)) - method
    missing = sorted(f for f in figures if f not in published)
    assert not missing, missing
    assert "{{" not in post


def test_write_up_images_are_the_current_charts():
    for asset, plot in [
        ("llm-bench-speculative", "speculative"),
        ("llm-bench-speculative-phone", "speculative-phone"),
        ("llm-bench-concurrency", "concurrency"),
        ("llm-bench-concurrency-phone", "concurrency-phone"),
        ("llm-bench-context", "context"),
        ("llm-bench-context-phone", "context-phone"),
    ]:
        assert (ROOT / f"docs/assets/{asset}.png").read_bytes() == (ROOT / f"results/plots/{plot}.png").read_bytes()
    post = (ROOT / "docs/blog" / next((ROOT / "docs/blog").glob("*-Post.html")).name).read_text()
    # favicon.png belongs to the website; every picture the post shows must be in this repository.
    for name in re.findall(r'(?:src|srcset)="\.\./assets/([^"]+)"', post):
        assert (ROOT / "docs/assets" / name).is_file(), name
