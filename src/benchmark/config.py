"""The run matrix (committed) and machine-specific paths (not committed)."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

KINDS = ("speed", "context", "quality")


@dataclass(frozen=True)
class Model:
    name: str
    label: str
    family: str
    quant: str
    binary: str
    file: str
    draft: str
    spec_type: str
    draft_max: int
    args: tuple[str, ...] = ()


@dataclass(frozen=True)
class Case:
    """One server launch and the requests sent to it."""

    experiment: str
    kind: str
    model: Model
    speculative: bool
    parallel: int
    context: int  # per request slot

    @property
    def id(self) -> str:
        spec = "spec" if self.speculative else "nospec"
        return f"{self.experiment}.{self.model.name}.{spec}.p{self.parallel}.c{self.context}"

    def describe(self) -> dict:
        row = asdict(self)
        row.update({f"model_{k}": v for k, v in row.pop("model").items() if k in ("name", "label", "family", "quant")})
        return {"case": self.id, **row}


def load_matrix(path: Path) -> tuple[dict, list[Case]]:
    data = tomllib.loads(path.read_text())
    models = {}
    for name, entry in data["models"].items():
        models[name] = Model(name=name, args=tuple(entry.pop("args", [])), **entry)
    cases: dict[str, Case] = {}
    for experiment, spec in data["experiments"].items():
        if spec["kind"] not in KINDS:
            raise ValueError(f"unknown experiment kind {spec['kind']!r}")
        for name in spec["models"]:
            for speculative in spec.get("speculative", [True]):
                for parallel in spec.get("parallel", [1]):
                    for context in spec.get("context", [8192]):
                        case = Case(experiment, spec["kind"], models[name], speculative, parallel, context)
                        cases[case.id] = case
    return data["settings"], list(cases.values())


class Paths:
    """Expands {name} placeholders from the local paths file."""

    def __init__(self, path: Path):
        if not path.exists():
            raise SystemExit(f"{path} not found. Copy config/paths.example.toml and edit it.")
        self.values = {k: str(Path(v).expanduser()) for k, v in tomllib.loads(path.read_text()).items()}

    def expand(self, text: str) -> str:
        return text.format_map(self.values) if "{" in text and not text.startswith('{"') else text


def server_command(case: Case, settings: dict, expand=lambda text: text) -> list[str]:
    model = case.model
    command = [
        expand(model.binary),
        "--host", "127.0.0.1", "--port", str(settings["port"]),
        "-m", expand(model.file),
        "-c", str(case.context * case.parallel), "-np", str(case.parallel),
        "-ngl", "99", "--flash-attn", "on", "--jinja",
        "--fit", "off",  # never shrink the context silently
        "--cache-ram", "0", "--no-webui",
    ]
    if case.speculative:
        command += [
            "--spec-type", model.spec_type, "--spec-draft-model", expand(model.draft),
            "--spec-draft-n-max", str(model.draft_max), "--spec-draft-ngl", "99",
        ]
    return command + [expand(a) for a in model.args]
