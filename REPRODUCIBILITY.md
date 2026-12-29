# SR-Cert · Experiment settings

[Quick start](README.md#quick-start) · [Data and seeds](#data-and-seeds) · [Search and budgets](#search-and-budgets) · [Blind grading](#blind-grading) · [Environment](#environment)

## Scope

The implementation follows the SR-Cert v5.7.1 search used in the main LLM-SRBench comparison. The package includes the solver, pointwise verifier and optional proposal and grading clients. ERBench, SRSD, agent integrations, ablation sweeps and independent baseline training pipelines are outside this package.

- `python run.py demo` solves a synthetic problem with a fixed, local proposal. `search` without `--online` evaluates the initial search library.
- `search --online` performs a language-guided search. `grade --online` requests a judgment. Both can cost money. Each command processes a single task and refuses to overwrite an existing output.

## Data and seeds

The [LLM-SRBench dataset](https://huggingface.co/datasets/nnheui/llm-srbench) revision `4f22d48100d94125d3af1e7bd40897fcc7f9597d` contains 111 Transform and 129 Synth tasks in the evaluated files. Synth comprises 44 oscillator, 36 chemical reaction, 24 population and 25 materials tasks. Obtain the original files separately. The search loader projects only task names, symbols, symbol descriptions and roles from Parquet. It reads only `train` from HDF5.

[`configs/tasks.csv`](configs/tasks.csv) contains one line per task. `source` groups variants of the same Transform law; 56 Transform sources and 129 Synth tasks give 185 source groups. `development=1` identifies the 37 tasks excluded from the 203-task comparison. `seed` initializes Python and NumPy for the task, not the remote provider's sampler.

| Operation | Seed | Rule |
|---|---:|---|
| Holdout H | 20261120 | Permute discovery rows and reserve 20% |
| Fit and validation | 42 | Permute the remainder and divide it 80:20 |
| Assembly library | 0 | At most 1,200 fit rows |
| Search checks J | 1 | At most 4,000 fit and validation rows, sampled without replacement |
| Independent probes | 20261121 | 2,000 points in the observed box and 2,000 in a widened box |

For 4,000 Synth discovery rows this produces 2,560 fit, 640 validation and 800 holdout rows. A holdout pass is necessary but not sufficient for acceptance. Candidate agreement is relative to the explored fits, not an assertion of unique identifiability.

## Search and budgets

[`configs/paper.json`](configs/paper.json) supplies the search settings for [`run.py`](run.py). The main comparison uses high reasoning effort, at most five SR-Cert proposal rounds, a 900-second task deadline, a 200,000-token budget and at most 8,000 output tokens per request.

The [online client](sr_cert/llm.py) reads `SR_CERT_CHAT_URL` and `SR_CERT_API_KEY` from the environment. The endpoint must accept `model`, `reasoning_effort`, `messages` and `max_tokens` and return a chat completion with token usage. Only send data you may share with your provider.

Input reservation is 110% of the `o200k_base` token count of the compact messages object, rounded up, plus 256 tokens. `tiktoken` may fetch the encoding on first use. Reservations are estimates; the client charges reported usage and does not retry failed requests.

The paper runs used Linux. Use a single process per task and limit numerical library threads for timing comparisons. On a POSIX main thread, symbolic polishing is interruptible; other platforms check time after polishing. The task deadline is not a process-level wall-clock guarantee.

Table 1 aligns reasoning effort, not total search budgets. The paper uses the following baseline settings:

| System | Search settings |
|---|---|
| [LLM-SR](https://github.com/deep-symbolic-mathematics/LLM-SR) | 200 samples, four per prompt, ten islands, up to 2,000 rows |
| [IGSR](https://github.com/DrShushen/IGSR) | 30 expansions, depth ten, up to 4,000 rows, 80:20 split with seed 42 |
| [SR-Scientist](https://github.com/GAIR-NLP/SR-Scientist) | Three rounds of up to 25 calls, up to 2,000 rows |
| [SRHarness](https://github.com/yuzhTHU/SRHarness) | 30 rounds, all discovery rows, 80:20 fit/validation split |
| SRHarness-shared | 30 rounds, same 80% search rows as SR-Cert, 900 seconds and 200,000 tokens, 32,768 output tokens reserved per request |

## Blind grading

Grading runs after the prediction has been written. Install the benchmark and online extras, plus the `sr_harness_engine` module from [SRHarness](https://github.com/yuzhTHU/SRHarness) version 1.0.8. With Python 3.12 or later and a local checkout of that version, the engine can be used by adding its `src` directory to `PYTHONPATH`. No external baseline code is bundled.

```bash
python run.py grade --data data/llm-srbench --result runs/PO0.json --online --out runs/PO0-grade.json
```

The grade command sends the reference, prediction and sign assumptions to the configured judge, without system names or acceptance decisions. The paper uses GPT-6.2-Sol at medium reasoning effort. See [judge prompt](configs/judge_prompt.txt) and [sign assumptions](configs/assumptions.csv). Missing predictions count as incorrect. Grading tokens are separate from search tokens.

Following the SRHarness benchmark protocol, `sr_cert/grading.py` normalizes time-dependent variable notation and mathematical constants. It fits unresolved oscillator and reaction constants on discovery rows using nonnegative least squares with multiple starting points. In the local comparison, 181 reference strings matched exactly and 59 differed only in numerical literals, with maximum absolute difference below 4.35e-12.

## Environment

To run the [offline tests](tests/) from the repository root:

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

Local checks used Python 3.13.13, NumPy 2.5.4, SciPy 1.18.1, SymPy 1.14.0, h5py 3.16.0 and PyArrow 26.0.1. These are validation versions, not a claim that every historical run used this environment. Use the upstream terms for all external datasets, model services and dependencies.
