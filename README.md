<p align="center">
  <img src="assets/sr-cert.svg" width="100%" alt="SR-Cert — Symbolic Regression">
</p>

<p align="center">
  <strong>LLMs Propose, Data Decide:</strong><br>
  <strong>Separating Language-Guided Proposal from Data-Grounded Verification in Equation Discovery</strong>
</p>

<p align="center">
  <a href="#quick-start"><strong>Quick&nbsp;start</strong></a> ·
  <a href="#how-it-works"><strong>Method</strong></a> ·
  <a href="#results"><strong>Results</strong></a> ·
  <a href="REPRODUCIBILITY.md"><strong>Protocol</strong></a>
</p>

**When should an equation search stop?** In the example below, the equation with the lowest average error gets a coefficient wrong. SR-Cert lets a language model propose terms, then uses the observations to decide whether to **accept** the fitted equation or **abstain**.

![A lower average error favors the wrong coefficient. SR-Cert fits the proposed terms, checks the residuals and tests one equation on held-out data.](assets/overview.png)

## Quick start

Use **Python 3.10+** in a fresh environment. The demo runs locally without a dataset, model or API key.

```bash
git clone https://github.com/ZDB932-ai/SR-Cert.git
cd SR-Cert
python -m pip install -e .
python run.py demo
```

The demo supplies two terms, `x**4` and `x`. The solver fits their coefficients and an intercept, then tests the resulting equation on unseen rows.

```json
{
  "formula": "2*x**4 - x + 1",
  "decision": "certify_function",
  "holdout_rho": 0.0,
  "tokens": 0
}
```

`holdout_rho` is the largest ratio of a held-out residual to its tolerance. A value above 1 means at least one observation violates the error model. A returned formula alone does **not** mean the verifier accepted it.

<details>
<summary><strong>Use your own CSV or NumPy arrays</strong></summary>

Use a header and at least five rows of finite numbers. Give each column a distinct Python identifier. Every column except the target becomes an input, so leave out row IDs and reference answers.

```bash
python run.py search --csv observations.csv --target y --out runs/local.json
```

Without `--online`, search uses the built-in term library and transformations only. Choose a fresh output path for each run.

```python
import numpy as np
from sr_cert import Task, solve

inputs = np.linspace(-2, 2, 128)
task = Task.from_arrays("quadratic", {"x": inputs}, inputs**2 + 3 * inputs)
formula, record = solve(task, rounds=0)
print(formula, record["function_verdict"])
```

The default error model covers rounding. For noisy measurements, pass an [`ErrorSpec`](sr_cert/errorbound.py) with the measurement noise scale to `solve` via `spec=`.

</details>

<details>
<summary><strong>Run one LLM-SRBench task or enable online proposals</strong></summary>

Obtain [LLM-SRBench](https://huggingface.co/datasets/nnheui/llm-srbench) separately. The [dataset revision](configs/paper.json) and [task list](configs/tasks.csv) specify the paper setup. Place `lsr_bench_data.hdf5` and `data/lsr_*.parquet` under `data/llm-srbench/`.

```bash
python -m pip install -e ".[benchmark]"
python run.py search --data data/llm-srbench --task PO0 --out runs/PO0-initial.json
```

**Online requests can incur charges.** Set `SR_CERT_CHAT_URL` to your full chat-completions endpoint and `SR_CERT_API_KEY` in your environment. Choose a model available to you. The endpoint receives task descriptions, variable summaries and search diagnostics. See the [request format and budgets](REPRODUCIBILITY.md#search-and-budgets).

```bash
python -m pip install -e ".[benchmark,online]"
python run.py search --data data/llm-srbench --task PO0 --online --model gpt-6.1-terra --out runs/PO0.json
```

[Blind grading](REPRODUCIBILITY.md#blind-grading) is a separate, optional operation. The verifier never sees the reference equation during search.

</details>

## How it works

![SR-Cert pipeline: the proposer suggests terms, the solver fits candidates on the search split, and R-cert checks pointwise error, predictive agreement and a one-time holdout.](assets/framework.png)

1. **Propose and fit.** The [proposer](sr_cert/propose.py) reads the task description and residuals. The [solver](sr_cert/assemble.py) combines terms, fits coefficients and tests reversible transformations of the target.
2. **Check each observation.** [R-cert](sr_cert/certify.py) compares each residual with a [tolerance](sr_cert/errorbound.py) that accounts for input precision, target precision and numerical roundoff. A low average error cannot cancel an individual violation.
3. **Look for disagreement.** After removing redundant terms, the verifier compares surviving fits on [new inputs](sr_cert/probes.py). If they disagree, the data have not settled the choice.
4. **Test once.** The [search loop](sr_cert/loop.py) locks one equation before testing it on the reserved 20% of observations. Holdout residuals never feed back into search.

### Why a good fit can be misleading

![Two examples: the lower-NMSE fit violates 1,993 tolerances, and five stress equations that fit the observed trajectory diverge at a fixed temperature.](assets/verification.png)

**Left:** The wrong equation has lower normalized mean squared error (NMSE), yet violates the tolerances at **1,993 of 2,000** observations. The correct equation violates none.

**Right:** Five equations agree when temperature rises with strain. Fix the temperature at **423 K** and they predict different stress curves. SR-Cert abstains. Agreement tests can expose alternatives found by search, but cannot prove that an equation is unique.

## Results

### Shared limits on LLM-SRBench

Both methods searched the same 80% of observations with limits of **200,000 tokens** and **900 seconds** per task. Each model ran on 111 Transform and 129 Synth tasks. Symbolic accuracy counts a correct returned equation even when the verifier abstains.

| Model | SRHarness | SR-Cert | Accuracy gain | SR-Cert tokens / SRHarness tokens |
|:---|---:|---:|---:|---:|
| GPT-6.1-Terra | 125/240 | **147/240** | **+9.2 pp** | **4.4%** |
| GPT-6-Luna | 72/240 | **112/240** | **+16.7 pp** | **6.8%** |

The gains came mainly from Synth: **35** more equations recovered with Terra and **36** more with Luna. On Transform, SR-Cert recovered 13 fewer with Terra and four more with Luna. Token counts exclude grading. SR-Cert used fewer model tokens but spent more time on local numerical work.

### How often did the verifier accept?

Across both models, SR-Cert accepted an equation in **232 of 480 runs** (48.3% coverage). Of the 232 accepted equations, **221 were correct** (95.3% precision) and 11 were wrong. In another 38 runs, SR-Cert returned a correct equation but abstained.

<details>
<summary><strong>Five-system comparison under system-specific budgets · Table 1</strong></summary>

Each system used its own [search budget](REPRODUCIBILITY.md#search-and-budgets). The SRHarness runs here are different from the shared-limit runs above.

<p align="center">
  <img src="assets/accuracy.png" width="640" alt="Symbolic accuracy for five systems on Transform, Synth and both suites. SR-Cert leads on Synth and overall with both models.">
</p>

| System | Terra accuracy | Tokens/task | Luna accuracy | Tokens/task |
|:---|---:|---:|---:|---:|
| LLM-SR | 16.3% | 155,690 | 18.3% | 215,926 |
| IGSR | 12.9% | 151,890 | 5.0% | 156,189 |
| SR-Scientist | 51.3% | 53,608 | 26.7% | 111,721 |
| SRHarness | 55.8% | 895,544 | 26.7% | 1,176,889 |
| **SR-Cert** | **61.3%** | **6,593** | **46.7%** | **10,079** |

</details>
