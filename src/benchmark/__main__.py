"""Command line: python -m benchmark {plan,quantise,run,report}."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import tomllib
from datetime import UTC, datetime
from pathlib import Path

from .config import Paths, load_matrix, server_command
from .runner import Runner, estimate_seconds
from .server import stop_cleanly_on_signals


def quantise(matrix: Path, paths: Paths, dry_run: bool) -> None:
    for spec in tomllib.loads(matrix.read_text()).get("quantise", {}).values():
        source = Path(paths.expand(spec["source"])).resolve()
        for kind, template in spec["outputs"].items():
            output = Path(paths.expand(template)).resolve()
            if output.is_relative_to(source.parent):
                raise SystemExit(f"Refusing to write into the source model directory: {output}")
            if output.exists():
                print(f"exists, skipping: {output.name}")
                continue
            partial = output.with_suffix(".partial")
            command = [paths.expand(spec["binary"]), str(source), str(partial), kind]
            print(shlex.join(command))
            if not dry_run:
                output.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(command, check=True)
                partial.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m benchmark")
    parser.add_argument("action", choices=["plan", "quantise", "run", "report"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--matrix", type=Path, default=Path("config/matrix.toml"))
    parser.add_argument("--paths", type=Path, default=Path("config/paths.local.toml"))
    parser.add_argument("--only", action="append", help="run only this experiment (repeatable)")
    parser.add_argument("--pilot", action="store_true", help="every case once with very few requests")
    parser.add_argument("--run-id", help="name of the run; reuse it to resume")
    parser.add_argument("--dry-run", action="store_true", help="with quantise: print the commands only")
    args = parser.parse_args()
    stop_cleanly_on_signals()
    root = args.root.resolve()

    if args.action == "report":
        from .report import write_report  # imported late: needs matplotlib

        if not args.run_id:
            parser.error("report needs --run-id")
        write_report(root / "results/runs" / args.run_id, root)
        return

    paths = Paths(root / args.paths)
    if args.action == "quantise":
        quantise(root / args.matrix, paths, args.dry_run)
        return

    settings, cases = load_matrix(root / args.matrix)
    if args.only:
        cases = [c for c in cases if c.experiment in args.only]
    if args.action == "plan":
        for case in cases:
            print(f"# {case.id}\n{shlex.join(server_command(case, settings, paths.expand))}")
        print(f"\n{len(cases)} cases")
        return

    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + ("-pilot" if args.pilot else "")
    # Pilot output is throwaway, so it stays out of the published results.
    out = root / "results" / ("work/pilot" if args.pilot else "runs") / run_id
    runner = Runner(settings, paths, root, out, root / "results/work" / run_id, args.pilot)
    rows = runner.run(cases)
    problems = [r for r in rows if r["status"] != "ok"]
    print(f"\n{len(rows) - len(problems)} cases ok, {len(problems)} not. Results: {out.relative_to(root)}")
    for row in problems:
        print(f"  {row['status']}: {row['case']}: {row['error']}")
    if args.pilot:
        seconds = estimate_seconds(rows, out, settings, len(runner.prompts), len(runner.questions))
        print(f"Estimated full run for the cases that worked: {seconds / 60:.0f} minutes")


if __name__ == "__main__":
    main()
