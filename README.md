<p align="center">
  <img src="assets/sr-cert.svg" width="100%" alt="SR-Cert · LLMs propose. Data decide. Changing one held-out value from 2.788 to 3.788 flips the verdict without changing the fitted curve.">
</p>

<p align="center">
  <a href="#quick-start"><strong>Demo</strong></a> ·
  <a href="#your-data"><strong>Your&nbsp;data</strong></a> ·
  <a href="#verification"><strong>Method</strong></a> ·
  <a href="#results"><strong>Results</strong></a> ·
  <a href="REPRODUCIBILITY.md"><strong>Guide</strong></a>
</p>

**SR-Cert is a symbolic regression solver that can abstain.** It searches for an equation and reports separately whether the observations support it.

<p align="center">
  <a href="assets/overview.png"><img src="assets/overview.png" width="680" alt="Overview: a lower average error favors 3 sin(x) + 0.9x, but SR-Cert fits the proposed terms and accepts 3 sin(x) + x."></a>
</p>

On LLM-SRBench, **221 of the 232 equations SR-Cert accepted were correct** (95.3% precision). Ranking the same predictions by validation error [selected 192 correct equations](#results) at the same coverage.

## Quick start

Run the offline demo with **Python 3.10+**. No dataset, model weights or API key required.

```bash
git clone https://github.com/ZDB932-ai/SR-Cert.git
cd SR-Cert
python -m pip install -e .
python run.py demo
```

The [demo](run.py) supplies two terms, `x**4` and `x`. SR-Cert uses 82 rows for fitting, 20 for validation and 26 for a final test.

```json
{
  "formula": "2*x**4 - x + 1",
  "decision": "certify_function",
  "holdout_rho": 0.0,
  "tokens": 0
}
```

**Change one reading.** At *x* ≈ 1.096, raise one held-out value from 2.788 to 3.788. Search never sees that change, so the equation stays identical. The verdict flips to `abstain: failed held-out cert check`.

<details>
<summary><strong>Run both cases in Python</strong></summary>

Run this from the repository root:

```python
import numpy as np
from run import ExampleProposer
from sr_cert import Task, solve

inputs = np.random.default_rng(42).uniform(-2, 2, 128)
targets = 2 * inputs**4 - inputs + 1
for shift in (0, 1):
    task = Task.from_arrays("quartic", {"x": inputs}, targets.copy())
    task.y[task.cert[0]] += shift
    formula, record = solve(
        task, client=ExampleProposer(), rounds=1,
        table_kind="none", use_prior_transforms=False,
    )
    print(formula, "|", record["function_verdict"])
```

```text
2*x**4 - x + 1 | certify_function
2*x**4 - x + 1 | abstain: failed held-out cert check
```

`ExampleProposer` always supplies the same two terms. The [holdout test](tests/test_release.py) also checks that changing held-out targets leaves the proposal prompt unchanged.

</details>

## Your data

Use a CSV with a header and at least five rows of finite numbers. Column names must be distinct Python identifiers. Remove row IDs and reference answers: every column except the target becomes an input.

```bash
python run.py search --csv observations.csv --target y --out runs/fit.json
```

Use a fresh output path for each run. In the JSON file, **read `accepted` before `formula`**. If `accepted` is false, `decision` explains why.

<details>
<summary><strong>Use NumPy arrays instead</strong> · Python API</summary>

```python
import numpy as np
from sr_cert import Task, solve

inputs = np.linspace(-2, 2, 128)
task = Task.from_arrays("quadratic", {"x": inputs}, inputs**2 + 3 * inputs)
formula, record = solve(task, rounds=0)
print(record["function_verdict"], formula)
```

The default tolerance accounts for rounding. If your instrument also has a known absolute error bound of 0.01 on the target, declare it in the target's units before solving:

```python
task.meta["noise_abs"] = 0.01
formula, record = solve(task, rounds=0)
print(record["function_verdict"], formula)
```

This bound enters both the [pointwise tolerances](sr_cert/errorbound.py) and the [comparison of competing predictions](sr_cert/certify.py).

</details>

By default, search uses a local term library. For language-guided proposals, see [online search and costs](REPRODUCIBILITY.md#online-search). To try a benchmark problem, [run one LLM-SRBench task](REPRODUCIBILITY.md#run-one-task).

## Verification

A [language model](sr_cert/propose.py) can suggest terms. The [numerical solver](sr_cert/assemble.py) fits their coefficients. Three checks determine whether SR-Cert accepts the result.

<p align="center">
  <a href="assets/framework.png"><img src="assets/framework.png" width="100%" alt="Framework: search uses 80% of the rows. R-cert checks pointwise errors and agreement between candidates, then tests one locked equation on the remaining 20%."></a>
</p>

1. **Does every checked row fit?** [R-cert](sr_cert/certify.py) compares each error with its own tolerance. A low average cannot hide one incompatible observation.
2. **Do the surviving fits agree?** After pruning redundant terms, SR-Cert compares predictions on [new inputs](sr_cert/probes.py) inside and beyond the observed ranges. If surviving functions disagree, SR-Cert abstains.
3. **Does the fit hold up on unseen rows?** The [search loop](sr_cert/loop.py) locks one equation before testing it on the reserved 20%. If any absolute error exceeds its tolerance (`holdout_rho > 1`), SR-Cert abstains without refitting.

<details>
<summary><strong>Which residual passes: 0.81 or 2.89?</strong></summary>

On `NCT028`, the **larger** residual passes. These two points have different tolerances because rounding the inputs affects the predictions by different amounts.

| Fit | Error | Tolerance | Ratio |
|:---|---:|---:|---:|
| Lower NMSE | 0.81 | 0.43 | **1.88 · fail** |
| Reference | 2.89 | 8.50 | **0.34 · pass** |

The first fit improves normalized mean squared error by 32.4% relative to the reference but violates **1,993 of 2,000** tolerances. The reference violates none. [Inspect the two points](assets/verification.png).

</details>

Acceptance is relative to the error model and the candidates found. It does not prove that the equation is unique.

## Results

### If you keep 232 equations, how many are wrong?

We gave three rules the same **480 LLM-SRBench predictions** and matched the number of acceptances. Each square is one accepted equation. Orange marks an error.

![Of 232 acceptances per rule, validation NMSE gives 40 errors, the worst pointwise ratio gives 24, and SR-Cert gives 11.](assets/selection.svg)

All three rules require a holdout pass. Ranking by validation NMSE leaves **40 errors**. Ranking by the worst error relative to tolerance on the search rows leaves **24**. SR-Cert also checks agreement and accepts **11** wrong equations.

SR-Cert accepted **232 of 480** predictions (48.3% coverage). **221 of 232** were correct (95.3% precision). It also withheld 38 correct predictions.

### How many equations did search recover?

Recovery counts a correct formula even when the verifier abstains. SR-Cert and SRHarness searched the same 80% of the data with limits of **200,000 tokens and 900 seconds** per task.

| Model | SRHarness | SR-Cert | Gain |
|:---|---:|---:|---:|
| Terra | 125/240 | **147/240** | +9.2 pp |
| Luna | 72/240 | **112/240** | +16.7 pp |

SR-Cert used **4.4%** as many search tokens as SRHarness with GPT-6.1-Terra and **6.8%** with GPT-6-Luna, excluding grading. It spent more time on local computation.

On Synth, SR-Cert recovered 35 more equations with Terra and 36 more with Luna. On Transform it recovered 13 fewer with Terra and four more with Luna.

[Five-system comparison](REPRODUCIBILITY.md#five-system-comparison) · [Search budgets](REPRODUCIBILITY.md#search-and-budgets) · [Blind grading](REPRODUCIBILITY.md#blind-grading) · [Run the tests](REPRODUCIBILITY.md#environment)
