# SR-Cert

**LLMs Propose, Data Decide: Separating Language-Guided Proposal from Data-Grounded Verification in Equation Discovery**

**Paper authors:** Debang Zhang<sup>1</sup>, Haoyang Yu<sup>1</sup>, Cheng Liu<sup>1</sup>, Hanyuhe Zhang<sup>2</sup>, Haozhe Jia<sup>1</sup>, Lei Wang<sup>3</sup>, Wenshuo Chen<sup>4</sup>

<sup>1</sup> Shandong University, China · <sup>2</sup> Sichuan University, China · <sup>3</sup> Griffith University, Australia · <sup>4</sup> The Hong Kong University of Science and Technology, China

SR-Cert asks a language model for terms and reversible target transformations. A numerical solver fits equations, tests pointwise residuals against precision-dependent tolerances, and checks whether the surviving candidates agree on new inputs. It tests one locked equation on held-out observations. A search can return a formula and still abstain.

## Run the solver offline

From the repository root, in a fresh Python 3.10 or newer environment:

```bash
python -m pip install -e ".[test]"
python run.py demo
python -m pytest -q
```

The demo supplies `x**4` and `x` as a fixed proposal to an empty library, with prior transformations disabled. It fits `2*x**4 - x + 1`, checks agreement and evaluates the locked equation on unseen rows. This exercises the solver and verifier, not a model's ability to discover terms.

For a CSV with numeric columns `x`, `z`, `y`, where `y` is the target:

```bash
python run.py search --csv observations.csv --target y --out runs/local.json
```

The default search runs initialization only, using the generic library and prior transformations. Use finite numeric columns with distinct variable names and omit any row IDs, references or test data. For noisy data, supply an explicit error model via the Python API instead of interpreting a rounding-only tolerance as measurement noise.

```python
import numpy as np
from sr_cert import Task, solve

inputs = np.linspace(-2, 2, 128)
task = Task.from_arrays("quadratic", {"x": inputs}, inputs**2 + 3 * inputs)
formula, record = solve(task, rounds=0)
print(formula, record["function_verdict"])
```

## Run a benchmark task

Install the loader with `python -m pip install -e ".[benchmark]"`. Obtain [LLM-SRBench](https://huggingface.co/datasets/nnheui/llm-srbench) from the publisher under its access terms. Use the revision in [configs/paper.json](configs/paper.json). The example expects `data/llm-srbench/lsr_bench_data.hdf5` and `data/llm-srbench/data/lsr_*.parquet`.

```bash
python run.py search --data data/llm-srbench --task PO0 --out runs/PO0-initial.json
```

**Online search is optional and may incur costs.** Install `python -m pip install -e ".[benchmark,online]"`. Set `SR_CERT_CHAT_URL` to a complete chat-completions endpoint and `SR_CERT_API_KEY` in your environment. The endpoint must accept the model identifier, `reasoning_effort`, `messages` and `max_tokens`, and return token usage. Use a model available to you; changing the model changes the experiment.

```bash
python run.py search --data data/llm-srbench --task PO0 --online --model gpt-6.1-terra --out runs/PO0.json
```

Online search sends problem descriptions, variable summaries and diagnostic feedback to the configured endpoint. Only use data you may share. Grading is a separate opt-in command with an additional dependency described in [Reproduction notes](REPRODUCIBILITY.md#blind-grading).

## Code map

- [Search loop](sr_cert/loop.py) — proposal rounds, competitors, stopping and final holdout test.
- [Proposal](sr_cert/propose.py) and [assembly](sr_cert/assemble.py) — prompt, term templates, beam search and coefficient fitting.
- [Error bounds](sr_cert/errorbound.py) and [verification](sr_cert/certify.py) — pointwise checks, pruning, agreement and representative selection.
- [Task list](configs/tasks.csv) — benchmark task IDs, source groups and random seeds.
- [Reproduction notes](REPRODUCIBILITY.md) — split seeds, baselines, grading and scope.
