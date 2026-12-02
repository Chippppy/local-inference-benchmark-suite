# Local Inference Benchmark Suite

[![CI](https://github.com/Chippppy/local-inference-benchmark-suite/actions/workflows/ci.yml/badge.svg)](https://github.com/Chippppy/local-inference-benchmark-suite/actions/workflows/ci.yml)

## What this is

You can run an AI model on your own computer instead of using an online service. The problem is speed: the model writes its answer a few letters at a time, and large models are slow. There are several settings that are meant to help, and it's hard to tell which ones are worth using.

This project tries them one at a time and measures what happens. One example is shown below: a small, fast model guesses the next few pieces of text, and the large model only has to check them. The other tests send several requests at once, use longer inputs, and shrink the model file (like saving a photo at a smaller size). Each time, it also checks **whether the answers got worse**.

<picture>
  <source media="(max-width: 600px)" srcset="docs/assets/drafting-explainer-phone.svg">
  <img alt="A large model writing on its own, compared with a small model guessing ahead and the large model checking the guesses" src="docs/assets/drafting-explainer.svg">
</picture>

How fast are local models on one consumer GPU, what do speculative decoding, concurrency,
context length and quantisation change, and does any of it cost accuracy? One command runs
every case against llama.cpp and regenerates the tables and charts below.

## Findings

From run [`main-1`](results/runs/main-1/) on one RTX 5090. Every figure here is recalculated
from that data by [`tests/test_findings.py`](tests/test_findings.py).

- **Speculative decoding gave the biggest speed-up for one request at a time:** 2.37× faster on
  Muse Glimmer, 2.85× on Qwen and 1.32× on Inkling, for 1.5 to 3.4 GiB more memory.
- **The gain depends on the text.** Reasoning prompts gained 1.5× to 3.2×, chat prompts only
  1.1× to 2.2×.
- **Four requests at once got two to three times more done in total** (2.0× to 3.2×),
  while each request slowed and waited longer for its first token. Drafting still helped
  under load, but by less: 1.2× to 1.7×.
- **The smaller model file was faster and used less memory, with no change in accuracy that this test
  could detect.**
  Qwen at Q4_K_M ran 20% to 21% faster than at Q6_K in 4.8 GiB less memory, and scored 95 against 96
  out of 100.
- **The models differed most on long inputs.** The first token of a 24,600-token prompt
  took 7.2 s on Muse Glimmer, 7.6 s on Qwen and 14.2 s on Inkling.
- **All models scored 94 to 96 out of 100 on GSM8K**, with overlapping intervals. Four
  questions that most or all models "got wrong" look ambiguous or mislabelled in the answer
  key (`0306`, `0823`, `0962`, `1048`), so the models can't score much higher on this test.
- **Drafting did not change accuracy** (the same verdict on all 100 questions), but only 66
  answers were word-for-word identical despite greedy sampling.

### Suggested setups

| Use | Setup | Measured |
|---|---|---|
| One interactive user | Qwen Q4_K_M with drafting | 222 tokens/s, 19.6 GiB |
| Several agents at once | Muse Glimmer or Qwen Q6_K with drafting | About 354 to 361 tokens/s in total |
| Long documents | Muse Glimmer | 3,440 prompt tokens/s or more at every context size |
| Tight on memory | Muse Glimmer, or Qwen Q4_K_M, without drafting | 16.1 to 16.2 GiB |

These are based only on maths questions and ten prompts, so test them on your own work.

## Full results

<!-- results:start -->
Run `main-1` on NVIDIA GeForce RTX 5090 (driver 615.78.08). Data: [`results/runs/main-1/`](results/runs/main-1/). Values are the median across repeats, with the range in brackets.

### Speculative decoding

| Model | Speculative | Tokens/s | Speed-up | TTFT ms | Draft accepted | Peak MiB |
|---|---|---|---|---|---|---|
| Muse Glimmer 30B | off | 81.4 (81.4–81.4) | - | 99 (99–99) | - | 16,514 |
| Muse Glimmer 30B | on | 193.1 (192.8–193.6) | 2.37× | 87 (86–87) | 19% | 18,994 |
| Qwen 3.8 27B Q6_K | off | 64.4 (64.4–64.4) | - | 60 (59–60) | - | 21,558 |
| Qwen 3.8 27B Q6_K | on | 183.7 (183.7–183.9) | 2.85× | 62 (61–62) | 67% | 25,062 |
| Inkling 2 Mini | off | 95.2 (95.2–95.3) | - | 120 (119–121) | - | 17,866 |
| Inkling 2 Mini | on | 125.5 (125.1–125.5) | 1.32× | 121 (120–122) | 38% | 19,368 |

![Speculative decoding](results/plots/speculative.png)

### Concurrency

| Model | Speculative | Concurrent | Total tokens/s | Per request tokens/s | TTFT ms | Peak MiB |
|---|---|---|---|---|---|---|
| Muse Glimmer 30B | off | 1 | 80.6 (80.6–80.7) | 81.4 (81.4–81.4) | 99 (99–99) | 16,514 |
| Muse Glimmer 30B | off | 4 | 238.3 (236.9–239.4) | 60.9 (60.8–61.0) | 192 (191–202) | 17,122 |
| Muse Glimmer 30B | on | 1 | 183.6 (181.9–183.7) | 193.1 (192.8–193.6) | 87 (86–87) | 18,994 |
| Muse Glimmer 30B | on | 4 | 361.0 (355.8–364.2) | 98.4 (97.6–99.3) | 321 (297–350) | 19,754 |
| Qwen 3.8 27B Q6_K | off | 1 | 63.9 (63.9–63.9) | 64.4 (64.4–64.4) | 60 (59–60) | 21,558 |
| Qwen 3.8 27B Q6_K | off | 4 | 203.5 (203.4–203.7) | 51.9 (51.8–51.9) | 157 (137–157) | 22,910 |
| Qwen 3.8 27B Q6_K | on | 1 | 166.1 (165.9–166.2) | 183.7 (183.7–183.9) | 62 (61–62) | 25,062 |
| Qwen 3.8 27B Q6_K | on | 4 | 353.6 (347.6–356.9) | 100.0 (94.3–101.5) | 180 (179–189) | 28,358 |
| Inkling 2 Mini | off | 1 | 93.3 (93.2–93.4) | 95.2 (95.2–95.3) | 120 (119–121) | 17,866 |
| Inkling 2 Mini | off | 4 | 203.9 (195.2–204.0) | 52.4 (50.5–52.4) | 291 (280–296) | 19,368 |
| Inkling 2 Mini | on | 1 | 123.4 (123.3–123.5) | 125.5 (125.1–125.5) | 121 (120–122) | 19,368 |
| Inkling 2 Mini | on | 4 | 249.0 (246.4–250.0) | 62.8 (61.6–62.9) | 369 (362–370) | 21,066 |

![Concurrency](results/plots/concurrency.png)

### Context length

| Model | Context | Prompt tokens | Peak MiB | TTFT ms | Prompt tokens/s |
|---|---|---|---|---|---|
| Muse Glimmer 30B | 8,192 | 6,193 | 19,032 | 1819 (1804–2579) | 3471 (2572–3501) |
| Muse Glimmer 30B | 16,384 | 12,332 | 19,144 | 3630 (3557–4433) | 3440 (2907–3512) |
| Muse Glimmer 30B | 32,768 | 24,624 | 19,368 | 7184 (7160–7898) | 3460 (3199–3472) |
| Qwen 3.8 27B Q6_K | 8,192 | 6,133 | 25,068 | 1814 (1812–1883) | 3388 (3263–3391) |
| Qwen 3.8 27B Q6_K | 16,384 | 12,289 | 25,370 | 3657 (3654–3658) | 3366 (3364–3366) |
| Qwen 3.8 27B Q6_K | 32,768 | 24,574 | 25,994 | 7649 (7513–7663) | 3217 (3211–3275) |
| Inkling 2 Mini | 8,192 | 6,152 | 19,384 | 2666 (2650–3130) | 2344 (1992–2358) |
| Inkling 2 Mini | 16,384 | 12,291 | 20,464 | 5784 (5780–5909) | 2146 (2099–2147) |
| Inkling 2 Mini | 32,768 | 24,583 | 22,624 | 14218 (14215–14235) | 1738 (1736–1739) |

![Context length](results/plots/context.png)

### Qwen quantisation

| Quantisation | File GB | Speculative | Tokens/s | TTFT ms | Peak MiB |
|---|---|---|---|---|---|
| Q4_K_M | 16.8 | off | 78.1 (77.9–78.1) | 53 (53–54) | 16,594 |
| Q4_K_M | 16.8 | on | 221.7 (221.5–222.4) | 54 (54–55) | 20,098 |
| Q5_K_M | 19.5 | off | 69.5 (69.5–69.5) | 57 (56–57) | 19,002 |
| Q5_K_M | 19.5 | on | 201.4 (192.9–201.5) | 56 (55–57) | 22,506 |
| Q6_K | 22.4 | off | 64.5 (64.4–64.5) | 60 (60–60) | 21,560 |
| Q6_K | 22.4 | on | 184.1 (184.0–184.2) | 62 (61–62) | 25,064 |

### Accuracy (100 GSM8K questions)

| Model | Speculative | Correct | 95% interval | Median output tokens | Hit token limit | No ANSWER line |
|---|---|---|---|---|---|---|
| Muse Glimmer 30B | on | 95/100 | 89%–98% | 449 | 0 | 0 |
| Qwen 3.8 27B Q4_K_M | on | 95/100 | 89%–98% | 241 | 0 | 0 |
| Qwen 3.8 27B Q5_K_M | on | 95/100 | 89%–98% | 254 | 0 | 0 |
| Qwen 3.8 27B Q6_K | on | 96/100 | 90%–98% | 255 | 0 | 0 |
| Inkling 2 Mini | on | 94/100 | 88%–97% | 300 | 0 | 0 |
| Qwen 3.8 27B Q6_K | off | 96/100 | 90%–98% | 255 | 0 | 0 |

![Accuracy (100 GSM8K questions)](results/plots/quality.png)
<!-- results:end -->

## How the tests were run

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

## Running it yourself

![The demo: speed with and without speculative decoding, smaller model files, accuracy, and a rebuild of the report](docs/assets/llm-bench-demo.gif)

*Made from the commands' real output. It doesn't run a model.*

Needs an NVIDIA GPU, [llama.cpp](https://github.com/ggml-org/llama.cpp),
Git, [uv](https://docs.astral.sh/uv/) and the model files named in the matrix.

```bash
git clone https://github.com/Chippppy/local-inference-benchmark-suite
cd local-inference-benchmark-suite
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
- Ten prompts are a small sample of real workloads. Speed requests were capped at 512 output
  tokens, and for reasoning models most of those are reasoning.
- Ranges across repeats show run-to-run noise on the same prompts, not variation between
  prompts. Everything was measured in one session; power and temperature were not controlled.

---

[Write-up](https://harrychipman.com/posts/LocalInferenceBenchmark-Post.html) · [Results](docs/results.md) · [Architecture](docs/architecture.md)

MIT licence. GSM8K sample: MIT, copyright OpenAI.
