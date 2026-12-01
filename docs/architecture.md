# Architecture

```mermaid
flowchart LR
    M[config/matrix.toml] --> R[runner]
    P[config/paths.local.toml] --> R
    R -->|one per case| S[llama-server]
    R -->|streaming requests| S
    R -->|samples| G[nvidia-smi]
    R --> D[(results/runs/ID)]
    D --> T[report: tables and charts]
```

| Module | Responsibility |
|---|---|
| `config.py` | Expands the matrix into cases and server commands |
| `server.py` | Starts and stops the server, samples GPU memory |
| `client.py` | One measured streaming request |
| `runner.py` | Preflight checks, experiments, resumable result files, metadata |
| `scoring.py` | Answer extraction and confidence intervals |
| `report.py` | `docs/results.md`, charts and the README section |

A run directory holds `run.json` (hardware, versions, model hashes, commands with path
placeholders), `cases.csv`, `requests.csv`, `batches.csv` and `quality.csv`. Server logs
and pilot output go to `results/work/`, which is not committed because logs contain local
paths.

A case that fails, for example by running out of memory, is recorded with its error and the
run continues. Re-running with the same ID retries only cases that did not succeed.
`run.json` keeps the conditions of the first session; each resume adds its own record, and
the report states whether the code, hardware, settings or model files changed in between.
