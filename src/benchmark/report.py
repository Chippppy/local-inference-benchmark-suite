"""Turns one run directory into tables, charts and the README results section."""

from __future__ import annotations

import json
import textwrap
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .runner import read  # noqa: E402
from .scoring import wilson_interval  # noqa: E402

INK, MUTED, GRID = "#1c2733", "#52606f", "#d8e2ee"
SERIES = ["#2563c9", "#d9661f", "#0b8f6a"]  # validated categorical order
# Lab-notebook look: near-white paper and ink blue.
plt.rcParams.update({"figure.facecolor": "#fbfcfe", "axes.facecolor": "#fbfcfe",
                     "savefig.facecolor": "#fbfcfe", "text.color": "#1c2733", "font.family": "DejaVu Sans"})
START, END = "<!-- results:start -->", "<!-- results:end -->"


class Run:
    def __init__(self, directory: Path):
        self.directory = directory
        self.meta = json.loads((directory / "run.json").read_text())
        self.cases = {r["case"]: r for r in read(directory / "cases.csv")}
        self.requests, self.batches, self.quality = (defaultdict(list) for _ in range(3))
        for store, name in ((self.requests, "requests"), (self.batches, "batches"), (self.quality, "quality")):
            for row in read(directory / f"{name}.csv"):
                store[row["case"]].append(row)

    def select(self, experiment: str) -> list[dict]:
        return [c for c in self.cases.values() if c["experiment"] == experiment and c["status"] == "ok"]

    def per_repeat(self, case: str, field: str, category: str | None = None) -> list[float]:
        """One median across prompts for each repeat."""
        groups = defaultdict(list)
        for row in self.requests[case]:
            if row[field] and (category is None or row["category"] == category):
                groups[row["repeat"]].append(float(row[field]))
        return [median(v) for _, v in sorted(groups.items())]

    def acceptance(self, case: str) -> float | None:
        drafted = sum(int(r["draft_tokens"] or 0) for r in self.requests[case])
        accepted = sum(int(r["draft_accepted"] or 0) for r in self.requests[case])
        return accepted / drafted if drafted else None


def spread(values: list[float], digits: int = 1) -> str:
    """Median across repeats, with the range when there is more than one."""
    if not values:
        return "-"
    text = f"{median(values):.{digits}f}"
    if len(values) > 1:
        text += f" ({min(values):.{digits}f}–{max(values):.{digits}f})"
    return text


def table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def on(case: dict) -> bool:
    return case["speculative"] == "True"


def mib(case: dict) -> str:
    return f"{int(case['peak_mib']):,}"


def find(cases: list[dict], **match) -> dict | None:
    return next((c for c in cases if all(c[k] == str(v) for k, v in match.items())), None)


def speculative_section(run: Run) -> tuple[str, str]:
    cases = run.select("speculative")
    rows, categories = [], []
    for model in dict.fromkeys(c["model_name"] for c in cases):
        off, with_spec = (find(cases, model_name=model, speculative=s) for s in (False, True))
        for case in filter(None, (off, with_spec)):
            speed = run.per_repeat(case["case"], "tps")
            gain = "-"
            if on(case) and off:
                gain = f"{median(speed) / median(run.per_repeat(off['case'], 'tps')):.2f}×"
            accepted = run.acceptance(case["case"])
            rows.append([case["model_label"], "on" if on(case) else "off", spread(speed), gain,
                         spread(run.per_repeat(case["case"], "ttft_ms"), 0),
                         "-" if accepted is None else f"{accepted:.0%}", mib(case)])
        if off and with_spec:
            for category in sorted({r["category"] for r in run.requests[off["case"]]}):
                a, b = (median(run.per_repeat(c["case"], "tps", category)) for c in (off, with_spec))
                categories.append([off["model_label"], category, f"{a:.1f}", f"{b:.1f}", f"{b / a:.2f}×"])
    main = table(["Model", "Speculative", "Tokens/s", "Speed-up", "TTFT ms", "Draft accepted", "Peak MiB"], rows)
    by_category = table(["Model", "Prompt type", "Off tokens/s", "On tokens/s", "Speed-up"], categories)
    return main, by_category


def concurrency_section(run: Run) -> str:
    base, loaded = run.select("speculative"), run.select("concurrency")
    rows = []
    for case in loaded:
        single = find(base, model_name=case["model_name"], speculative=case["speculative"], context=case["context"])
        for current in filter(None, (single, case)):
            total = [float(b["aggregate_tps"]) for b in run.batches[current["case"]]]
            rows.append([current["model_label"], "on" if on(current) else "off", current["parallel"], spread(total),
                         spread(run.per_repeat(current["case"], "tps")),
                         spread(run.per_repeat(current["case"], "ttft_ms"), 0), mib(current)])
    return table(["Model", "Speculative", "Concurrent", "Total tokens/s", "Per request tokens/s", "TTFT ms",
                  "Peak MiB"], rows)


def context_section(run: Run) -> str:
    rows = []
    for case in run.select("context"):
        tokens = [float(r["prompt_tokens"]) for r in run.requests[case["case"]]]
        rows.append([case["model_label"], f"{int(case['context']):,}", f"{median(tokens):,.0f}", mib(case),
                     spread(run.per_repeat(case["case"], "ttft_ms"), 0),
                     spread(run.per_repeat(case["case"], "prompt_tps"), 0)])
    return table(["Model", "Context", "Prompt tokens", "Peak MiB", "TTFT ms", "Prompt tokens/s"], rows)


def quantisation_section(run: Run) -> str:
    rows = []
    for case in run.select("quantisation"):
        size = run.meta["models"][case["model_name"]]["files"][0]["bytes"] / 1e9
        rows.append([case["model_quant"], f"{size:.1f}", "on" if on(case) else "off",
                     spread(run.per_repeat(case["case"], "tps")),
                     spread(run.per_repeat(case["case"], "ttft_ms"), 0), mib(case)])
    return table(["Quantisation", "File GB", "Speculative", "Tokens/s", "TTFT ms", "Peak MiB"], rows)


def quality_rows(run: Run) -> list[dict]:
    out = []
    for case in run.select("quality") + run.select("quality_nospec"):
        answers = run.quality[case["case"]]
        correct = sum(int(a["correct"]) for a in answers)
        out.append({
            "label": case["model_label"], "spec": "on" if on(case) else "off", "correct": correct,
            "total": len(answers), "interval": wilson_interval(correct, len(answers)),
            "truncated": sum(a["finish_reason"] == "length" for a in answers),
            "unmarked": sum(a["found_by"] != "marker" for a in answers),
            "tokens": median(int(a["output_tokens"]) for a in answers),
        })
    return out


def quality_section(run: Run) -> str:
    rows = [[q["label"], q["spec"], f"{q['correct']}/{q['total']}",
             f"{q['interval'][0]:.0%}–{q['interval'][1]:.0%}", f"{q['tokens']:.0f}", q["truncated"], q["unmarked"]]
            for q in quality_rows(run)]
    return table(["Model", "Speculative", "Correct", "95% interval", "Median output tokens", "Hit token limit",
                  "No ANSWER line"], rows)


# ---- charts ----

def new_chart(title: str, unit: str, height: float = 4.2, narrow: bool = False):
    """narrow draws the same chart tall and thin, so its text stays readable on a phone."""
    figure, axes = plt.subplots(figsize=(4.4, height * 1.25) if narrow else (8, height), dpi=200 if narrow else 160)
    axes.set_title(textwrap.fill(title, 34) if narrow else title, loc="left", color=INK, fontsize=12 if narrow else 14)
    axes.set_ylabel(unit, color=MUTED, fontsize=11)
    axes.tick_params(colors=MUTED, labelsize=11, length=0)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    return figure, axes


def save(figure, axes, path: Path, narrow: bool = False) -> None:
    entries = len(axes.get_legend_handles_labels()[0])
    if entries > 1:
        columns = 1 if narrow else 3
        rows = -(-entries // columns)
        axes.set_title(axes.get_title(loc="left"), loc="left", color=INK, fontsize=12 if narrow else 14,
                       pad=20 * rows + 14)
        axes.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=columns, frameon=False, fontsize=11,
                    labelcolor=MUTED)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def paired_bars(run: Run, experiment: str, title: str, value, labels: tuple[str, str], path: Path,
                narrow: bool = False) -> None:
    cases = run.select(experiment)
    models = list(dict.fromkeys(c["model_name"] for c in cases))
    if not models:
        return
    figure, axes = new_chart(title, "tokens per second", narrow=narrow)
    for index, (speculative, label) in enumerate(zip((False, True), labels, strict=True)):
        for position, model in enumerate(models):
            case = find(cases, model_name=model, speculative=speculative)
            if not case:
                continue
            values = value(case)
            centre, x = median(values), position + (index - 0.5) * 0.36
            axes.bar(x, centre, 0.34, color=SERIES[index], label=label if position == 0 else None)
            axes.errorbar(x, centre, yerr=[[centre - min(values)], [max(values) - centre]], color=INK,
                          capsize=3, linewidth=1)
            axes.annotate(f"{centre:.0f}", (x, max(values)), xytext=(0, 4), textcoords="offset points",
                          ha="center", fontsize=11, color=INK)
    names = [find(cases, model_name=m)["model_label"] for m in models]
    axes.set_xticks(range(len(models)), [textwrap.fill(n, 9) for n in names] if narrow else names)
    save(figure, axes, path, narrow)


def context_chart(run: Run, path: Path, narrow: bool = False) -> None:
    cases = run.select("context")
    if not cases:
        return
    figure, axes = new_chart("Peak GPU memory by context size", "MiB", narrow=narrow)
    for index, model in enumerate(dict.fromkeys(c["model_name"] for c in cases)):
        mine = sorted((c for c in cases if c["model_name"] == model), key=lambda c: int(c["context"]))
        axes.plot([int(c["context"]) for c in mine], [int(c["peak_mib"]) for c in mine], marker="o",
                  markersize=7, linewidth=2, color=SERIES[index % 3], label=mine[0]["model_label"])
    sizes = sorted({int(c["context"]) for c in cases})
    axes.set_xticks(sizes, [f"{s:,}" for s in sizes])
    axes.set_xlabel("context tokens", color=MUTED, fontsize=11)
    total = run.meta["hardware"]["gpu_memory_mib"]
    axes.axhline(total, color=MUTED, linewidth=1, linestyle="--")
    axes.annotate("GPU capacity", (sizes[0], total), xytext=(0, 4), textcoords="offset points", color=MUTED,
                  fontsize=10)
    axes.set_ylim(0, total * 1.1)
    save(figure, axes, path, narrow)


def quality_chart(run: Run, path: Path) -> None:
    rows = quality_rows(run)
    if not rows:
        return
    figure, axes = new_chart("GSM8K accuracy with 95% intervals", "", height=0.5 * len(rows) + 1.6)
    axes.grid(axis="y", visible=False)
    axes.grid(axis="x", color=GRID, linewidth=0.8)
    for y, row in enumerate(rows):
        score, (low, high) = row["correct"] / row["total"], row["interval"]
        axes.errorbar(score * 100, y, xerr=[[(score - low) * 100], [(high - score) * 100]], fmt="o",
                      color=SERIES[0], markersize=7, capsize=3)
        axes.annotate(f"{score:.0%}", (score * 100, y), xytext=(0, 7), textcoords="offset points", ha="center",
                      fontsize=11, color=INK)
    axes.set_yticks(range(len(rows)), [f"{r['label']}{' (no spec)' if r['spec'] == 'off' else ''}" for r in rows])
    axes.invert_yaxis()
    axes.margins(y=0.15)
    axes.set_xlabel("percent correct (axis does not start at zero)", color=MUTED, fontsize=11)
    save(figure, axes, path)


def resume_note(meta: dict) -> str:
    """Whether the cases of a resumed run can be compared as one set of measurements."""
    later = meta["resumed"]
    # A session lists "models" only when a model file or server build differed from the first.
    changed = sorted({key for session in later for key, value in session.items()
                      if key != "started" and (key == "models" or value != meta.get(key))})
    times = f"Resumed {len(later)} time{'s' if len(later) > 1 else ''}"
    if changed:
        return f"{times}. These changed between sessions: {', '.join(changed)}."
    return f"{times}, with the same code, hardware and settings."


def write_report(directory: Path, root: Path) -> None:
    run = Run(directory)
    plots = root / "results/plots"
    plots.mkdir(parents=True, exist_ok=True)
    for narrow, suffix in ((False, ""), (True, "-phone")):
        paired_bars(run, "speculative", "Single-request generation speed",
                    lambda c: run.per_repeat(c["case"], "tps"), ("speculative off", "speculative on"),
                    plots / f"speculative{suffix}.png", narrow)
        paired_bars(run, "concurrency", "Total throughput with 4 concurrent requests",
                    lambda c: [float(b["aggregate_tps"]) for b in run.batches[c["case"]]],
                    ("speculative off", "speculative on"), plots / f"concurrency{suffix}.png", narrow)
        context_chart(run, plots / f"context{suffix}.png", narrow)
    quality_chart(run, plots / "quality.png")

    run_id = directory.name
    hardware = run.meta["hardware"]
    spec, categories = speculative_section(run)
    source = (f"Run `{run_id}` on {hardware['gpu']} (driver {hardware['driver']}). Data: "
              f"[`results/runs/{run_id}/`](results/runs/{run_id}/). Values are the median across repeats, "
              "with the range in brackets.")
    if run.meta.get("resumed"):
        source += " " + resume_note(run.meta)
    sections = [
        ("Speculative decoding", spec, "speculative.png"),
        ("Concurrency", concurrency_section(run), "concurrency.png"),
        ("Context length", context_section(run), "context.png"),
        ("Qwen quantisation", quantisation_section(run), None),
        ("Accuracy (100 GSM8K questions)", quality_section(run), "quality.png"),
    ]
    failed = [c for c in run.cases.values() if c["status"] != "ok"]
    failures = ""
    if failed:
        failures = "### Cases that did not run\n\n" + table(
            ["Case", "Status", "Reason"], [[c["case"], c["status"], c["error"]] for c in failed])

    def render(prefix: str) -> str:
        parts = [source.replace("](results/", f"]({prefix}results/")]
        for title, body, image in sections:
            picture = f"\n\n![{title}]({prefix}results/plots/{image})" if image and (plots / image).exists() else ""
            parts.append(f"### {title}\n\n{body}{picture}")
        return "\n\n".join(parts + ([failures] if failures else []))

    (root / "docs/results.md").write_text(
        "# Results\n\nGenerated by `python -m benchmark report`. Do not edit by hand.\n\n"
        f"{render('../')}\n\n### Speed by prompt type\n\n{categories}\n")
    readme = (root / "README.md").read_text()
    if START in readme and END in readme:
        head, rest = readme.split(START, 1)
        tail = rest.split(END, 1)[1]
        (root / "README.md").write_text(f"{head}{START}\n{render('')}\n{END}{tail}")
