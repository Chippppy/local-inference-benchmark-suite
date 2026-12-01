"""Runs the matrix: one server per case, results appended case by case."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import httpx

from . import scoring
from .client import BenchmarkClient
from .config import Case, Paths, server_command
from .server import (
    MemoryPeak,
    gpu_memory_mib,
    new_alias,
    nvidia_smi,
    port_is_free,
    start_server,
    stop_server,
    wait_healthy,
)

CASE_FIELDS = ["case", "experiment", "kind", "model_name", "model_label", "model_family", "model_quant",
               "speculative", "parallel", "context", "status", "error", "load_s", "baseline_mib", "peak_mib",
               "elapsed_s"]
REQUEST_FIELDS = ["case", "repeat", "prompt_id", "category", "ttft_ms", "total_ms", "prompt_tokens",
                  "output_tokens", "tps", "prompt_tps", "draft_tokens", "draft_accepted", "finish_reason"]
BATCH_FIELDS = ["case", "repeat", "requests", "output_tokens", "wall_s", "aggregate_tps"]
QUALITY_FIELDS = ["case", "question_id", "gold", "predicted", "found_by", "correct", "finish_reason",
                  "output_tokens", "total_ms"]


def append(path: Path, fields: list[str], rows: list[dict]) -> None:
    new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerows(rows)


def append_answers(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("a") as handle:
            for row in rows:
                entry = {k: row[k] for k in ("case", "question_id", "output_text")}
                handle.write(json.dumps(entry) + "\n")


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def long_prompt(count_tokens, target: int, repeat: int) -> str:
    """A synthetic log of about `target` tokens. Each repeat gets different numbers."""
    header = "Summarise the unusual events in this equipment log in three sentences.\n\n"

    def build(lines: int) -> str:
        return header + "\n".join(
            f"{i:06d} bay {(i * 7 + repeat) % 41} sensor {(i * 13 + repeat * 5) % 97} "
            f"reading {(i * 7919 + repeat * 101) % 10007} status {'fault' if i % 211 == repeat else 'ok'}"
            for i in range(lines)
        )

    lines = 200
    for _ in range(4):
        lines = max(1, int(lines * target / count_tokens(build(lines))))
    return build(lines)


class Runner:
    def __init__(self, settings: dict, paths: Paths, root: Path, out: Path, work: Path, pilot: bool = False):
        self.settings, self.paths, self.root, self.out, self.work, self.pilot = settings, paths, root, out, work, pilot
        self.url = f"http://127.0.0.1:{settings['port']}"
        self.prompts = json.loads((root / "examples/prompts.json").read_text())
        with (root / "examples/gsm8k/sample100.jsonl").open() as handle:
            self.questions = [json.loads(line) for line in handle]

    def log(self, message: str) -> None:
        line = f"{datetime.now().strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        with (self.work / "run.log").open("a") as handle:
            handle.write(line + "\n")

    # ---- safety ----

    def preflight(self) -> None:
        """Never share the GPU or a port with something the user is running."""
        self.require_free_port()
        used, limit = gpu_memory_mib(), self.settings["gpu_idle_limit_mib"]
        if used > limit:
            raise SystemExit(f"GPU memory in use is {used} MiB (limit {limit}). Free the GPU and try again.")

    def require_free_port(self) -> None:
        if not port_is_free(self.settings["port"]):
            raise SystemExit(f"Something is already listening on {self.url}. Stop it or change the port.")

    def wait_for_gpu_release(self) -> None:
        deadline = time.monotonic() + 60
        while gpu_memory_mib() > self.settings["gpu_idle_limit_mib"]:
            if time.monotonic() > deadline:
                raise SystemExit("GPU memory was not released; something else is using the GPU.")
            time.sleep(1)

    # ---- metadata ----

    def sha256(self, path: str) -> str:
        cache_path = self.work.parent / "hashes.json"
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        stat = Path(path).stat()
        key = f"{path}:{stat.st_size}:{stat.st_mtime_ns}"
        if key not in cache:
            self.log(f"hashing {Path(path).name}")
            with open(path, "rb") as handle:
                cache[key] = hashlib.file_digest(handle, "sha256").hexdigest()
            cache_path.write_text(json.dumps(cache, indent=1))
        return cache[key]

    def metadata(self, cases: list[Case]) -> None:
        def run(*command: str) -> str:
            result = subprocess.run(command, capture_output=True, text=True, cwd=self.root)
            return (result.stdout + result.stderr).strip()

        models = {}
        for case in cases:
            model = case.model
            files = [self.paths.expand(model.file), self.paths.expand(model.draft)]
            binary = self.paths.expand(model.binary)
            if model.name in models or not all(Path(f).is_file() for f in [*files, binary]):
                continue
            version = re.search(r"^version:.*$", run(binary, "--version"), re.MULTILINE)
            models[model.name] = {
                "label": model.label,
                "llama_server": version.group(0) if version else "unknown",
                "files": [{"name": Path(f).name, "bytes": Path(f).stat().st_size, "sha256": self.sha256(f)}
                          for f in files],
            }
        gpu, driver, total = nvidia_smi("name,driver_version,memory.total")
        path = self.out / "run.json"
        previous = json.loads(path.read_text()) if path.exists() else {}
        session = {
            "started": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": run("git", "rev-parse", "HEAD"),
            # The run writes under results/, so that folder does not count as a change to the code.
            "git_uncommitted_changes": bool(run("git", "status", "--porcelain", "--", ".", ":(exclude)results")),
            "hardware": {"gpu": gpu, "gpu_memory_mib": int(total), "driver": driver,
                         "platform": platform.platform()},
            "python": platform.python_version(),
            "settings": self.settings,
        }
        done = {r["case"] for r in read(self.out / "cases.csv") if r["status"] == "ok"}
        earlier = previous.get("models", {})
        # Commands keep the {placeholders}, so no local paths are published.
        commands = {c.id: server_command(c, self.settings) for c in cases if c.id not in done}
        if previous:
            # The first session's conditions are kept. Later ones are added beside them, never over them.
            changed = sorted(name for name, info in models.items() if earlier.get(name, info) != info)
            session = {**session, "models": changed} if changed else session
            data = {**previous, "resumed": [*previous.get("resumed", []), session]}
        else:
            data = {"command": "python -m benchmark run" + (" --pilot" if self.pilot else ""), **session}
        data["models"] = {**models, **earlier}
        data["server_commands"] = {**previous.get("server_commands", {}), **commands}
        path.write_text(json.dumps(data, indent=2) + "\n")

    # ---- experiments ----

    def request_row(self, case: Case, repeat: int, prompt_id: str, category: str, result: dict) -> dict:
        if result["output_tokens"] is None or result["tps"] is None:
            raise RuntimeError("the server did not report token counts and timings")
        rounded = {k: round(v, 3) if isinstance(v, float) else v for k, v in result.items()}
        return {**rounded, "case": case.id, "repeat": repeat, "prompt_id": prompt_id, "category": category}

    def speed(self, case: Case, client: BenchmarkClient) -> dict[str, list[dict]]:
        repeats = 1 if self.pilot else self.settings["repeats"]
        prompts = self.prompts[:2] if self.pilot else self.prompts
        requests, batches = [], []
        # With N slots, N copies of each prompt keep all slots busy.
        jobs = [p for p in prompts for _ in range(case.parallel)]
        for repeat in range(1, repeats + 1):
            def send(prompt: dict, repeat: int = repeat) -> dict:
                result = client.generate(prompt["text"], self.settings["max_tokens"], seed=repeat)
                return self.request_row(case, repeat, prompt["id"], prompt["category"], result)

            start = time.perf_counter()
            with ThreadPoolExecutor(case.parallel) as pool:
                rows = list(pool.map(send, jobs))
            wall = time.perf_counter() - start
            tokens = sum(r["output_tokens"] for r in rows)
            requests += rows
            batches.append({"case": case.id, "repeat": repeat, "requests": len(rows), "output_tokens": tokens,
                            "wall_s": round(wall, 3), "aggregate_tps": round(tokens / wall, 2)})
        return {"requests.csv": requests, "batches.csv": batches}

    def context(self, case: Case, client: BenchmarkClient) -> dict[str, list[dict]]:
        def count(text: str) -> int:
            response = client.client.post(f"{self.url}/tokenize", json={"content": text})
            response.raise_for_status()
            return len(response.json()["tokens"])

        target = int(case.context * self.settings["context_fill"])
        rows = []
        for repeat in range(1, (1 if self.pilot else self.settings["repeats"]) + 1):
            prompt = long_prompt(count, target, repeat)
            result = client.generate(prompt, self.settings["context_max_tokens"], seed=repeat)
            rows.append(self.request_row(case, repeat, f"log_{target}", "long-prompt", result))
        return {"requests.csv": rows}

    def quality(self, case: Case, client: BenchmarkClient) -> dict[str, list[dict]]:
        questions = self.questions[:4] if self.pilot else self.questions

        def ask(question: dict) -> dict:
            result = client.generate(question["question"] + scoring.SUFFIX, self.settings["quality_max_tokens"])
            value, how = scoring.predicted_number(result["output_text"])
            return {
                "case": case.id, "question_id": question["id"], "gold": question["answer"], "predicted": value,
                "found_by": how, "correct": int(scoring.is_correct(result["output_text"], question["answer"])),
                "finish_reason": result["finish_reason"], "output_tokens": result["output_tokens"],
                "total_ms": round(result["total_ms"], 1), "output_text": result["output_text"],
            }

        with ThreadPoolExecutor(case.parallel) as pool:
            return {"quality.csv": list(pool.map(ask, questions))}

    # ---- main loop ----

    def run_case(self, case: Case) -> dict:
        command = server_command(case, self.settings, self.paths.expand)
        row = {**case.describe(), "status": "ok", "error": "", "baseline_mib": gpu_memory_mib()}
        missing = [p for p in (case.model.binary, case.model.file, case.model.draft)
                   if not Path(self.paths.expand(p)).is_file()]
        if missing:
            return {**row, "status": "missing", "error": f"file not found: {Path(missing[0]).name}"}
        self.require_free_port()
        alias = new_alias()
        started = time.monotonic()
        process = client = None
        try:
            with MemoryPeak() as memory:
                process = start_server([*command, "--alias", alias], self.work / f"{case.id}.server.log")
                row["load_s"] = round(wait_healthy(process, self.url, alias), 1)
                client = BenchmarkClient(self.url)
                client.generate("Reply with the single word: ready", 8)  # warm-up, not recorded
                outputs = getattr(self, case.kind)(case, client)
                if process.poll() is not None:
                    raise RuntimeError(f"server exited with code {process.returncode} during the case")
            row["peak_mib"] = memory.peak
            fields = {"requests.csv": REQUEST_FIELDS, "batches.csv": BATCH_FIELDS, "quality.csv": QUALITY_FIELDS}
            for name, rows in outputs.items():
                append(self.out / name, fields[name], rows)
            # Model text goes in JSON Lines, never CSV, where it could be read as a spreadsheet formula.
            append_answers(self.out / "answers.jsonl", outputs.get("quality.csv", []))
        except (RuntimeError, httpx.HTTPError, ValueError) as error:
            row.update(status="failed", error=str(error)[:200])
        finally:
            if client:
                client.close()
            if process:
                stop_server(process)
        row["elapsed_s"] = round(time.monotonic() - started, 1)
        return row

    def discard(self, case_id: str) -> None:
        """Remove rows left by an earlier, unfinished or failed attempt at a case."""
        for name in ("cases.csv", "requests.csv", "batches.csv", "quality.csv"):
            path = self.out / name
            rows = read(path)
            if any(r["case"] == case_id for r in rows):
                path.unlink()
                append(path, list(rows[0]), [r for r in rows if r["case"] != case_id])
        answers = self.out / "answers.jsonl"
        if answers.exists():
            kept = [line for line in answers.read_text().splitlines() if json.loads(line)["case"] != case_id]
            answers.write_text("".join(f"{line}\n" for line in kept))

    def run(self, cases: list[Case]) -> list[dict]:
        self.out.mkdir(parents=True, exist_ok=True)
        self.work.mkdir(parents=True, exist_ok=True)
        self.preflight()
        self.metadata(cases)
        done = {r["case"] for r in read(self.out / "cases.csv") if r["status"] == "ok"}
        results = []
        for number, case in enumerate(cases, 1):
            if case.id in done:
                continue
            self.log(f"[{number}/{len(cases)}] {case.id}")
            self.discard(case.id)
            row = self.run_case(case)
            append(self.out / "cases.csv", CASE_FIELDS, [row])
            results.append(row)
            self.log(f"    {row['status']} in {row.get('elapsed_s', 0)}s, peak {row.get('peak_mib', '-')} MiB "
                     f"{row['error']}")
            self.wait_for_gpu_release()
        return results


def estimate_seconds(rows: list[dict], work_out: Path, settings: dict, prompts: int, questions: int) -> float:
    """Full-run time extrapolated from a pilot: load time plus measured request time."""
    requests, quality = read(work_out / "requests.csv"), read(work_out / "quality.csv")
    total = 0.0
    for row in rows:
        if row["status"] != "ok":
            continue
        load = float(row["load_s"]) + 5
        mine = [float(r["total_ms"]) / 1000 for r in requests if r["case"] == row["case"]]
        asked = [float(r["total_ms"]) / 1000 for r in quality if r["case"] == row["case"]]
        if asked:
            total += load + sum(asked) / len(asked) * questions / row["parallel"]
        elif mine:
            count = prompts if row["kind"] == "speed" else 1
            total += load + sum(mine) / len(mine) * count * settings["repeats"]
    return total
