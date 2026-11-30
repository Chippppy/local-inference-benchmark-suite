# Local Inference Benchmark Suite

**Status:** In progress. The measurement run is pending.

How fast are local models on one consumer GPU, what do speculative decoding, concurrency,
context length and quantisation change, and does any of it cost accuracy? One command runs
every case against llama.cpp and regenerates the tables and charts below.

## Results

<!-- results:start -->
No results yet.
<!-- results:end -->

## Method

| Experiment | Compares |
|---|---|
| Speculative decoding | Drafting off and on, one request at a time |
| Concurrency | The same prompts with four requests at once |
| Context length | 8k, 16k and 32k contexts, each with a prompt filling three quarters of it |
| Quantisation | One model at Q4_K_M, Q5_K_M and Q6_K, all built from the same BF16 file |
| Accuracy | 100 [GSM8K](examples/gsm8k/README.md) questions per model, and once with drafting off |

- Each case starts its own `llama-server`, sends one unrecorded warm-up request, then measures.
- Sampling is greedy with a fixed seed. Prompt caching is off.
- Speed cases use 10 prompts (code, chat, reasoning), capped at 512 output tokens, 3 repeats.
- Token counts and tokens per second are the server's. Time to first token is timed by the
  client and includes reasoning tokens.
- Peak memory is whole-GPU memory sampled five times a second, including a few hundred MiB
  used by the desktop. Each case records its starting level.
- `--fit off` stops llama.cpp from silently shrinking a context that does not fit.

All settings are in [`config/matrix.toml`](config/matrix.toml).

## Reproduce

Needs an NVIDIA GPU, [llama.cpp](https://github.com/ggml-org/llama.cpp),
[uv](https://docs.astral.sh/uv/) and the model files named in the matrix.

```bash
uv sync
cp config/paths.example.toml config/paths.local.toml   # point at your files
uv run python -m benchmark plan                        # print every server command
uv run python -m benchmark quantise                    # build the Qwen quantisations
uv run python -m benchmark run --pilot                 # short check and time estimate
uv run python -m benchmark run --run-id my-run         # full run; repeat to resume
uv run python -m benchmark report --run-id my-run      # tables, charts, this section
```

The runner refuses to start if the GPU is in use or its port is taken, and never stops other
processes.

## Limitations

- One machine and one GPU. Absolute speeds will differ elsewhere.
- The models differ in architecture, size and quantisation, so this is not a model ranking.
- Muse Glimmer needs a different llama.cpp build from the other two.
- 100 questions give roughly ±6 points of uncertainty near 90% accuracy, and GSM8K is
  public, so models may have seen it.
- Ten prompts are a small sample of real workloads.

MIT licence. GSM8K sample: MIT, copyright OpenAI.
