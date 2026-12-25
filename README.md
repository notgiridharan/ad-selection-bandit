# AI-Based Advertisement Selection System

Project 13, Big Bucks Innovation machine learning internship. A simulator in which an agent learns which advertisement to show by trying ads and observing simulated clicks (a multi-armed bandit).

> **Simulated data only.** No number in this repository is a real campaign result or a prediction of one.

## Results

Dataset ads, mean over 200 random seeds that were not used for tuning. Regret is the expected number of clicks lost compared with always showing the best ad; lower is better.

<!-- results -->
| Strategy | Regret, 2,000 rounds | Regret, 10,000 rounds | Found the best ad by 10,000 |
|---|---|---|---|
| UCB | 16.4 ± 2.2 | 46.7 ± 9.5 | 81.5% |
| Epsilon-greedy | 23.9 ± 2.1 | 74.7 ± 6.4 | 90.0% |
| Thompson sampling | 26.3 ± 1.2 | 54.2 ± 3.6 | 98.5% |
| Test-then-commit | 31.1 ± 3.6 | 142.5 ± 19.9 | 51.5% |
| UCB (textbook c=1.41) | 46.7 ± 0.3 | 198.0 ± 1.1 | 99.0% |
| Random | 54.0 ± 0.1 | 269.8 ± 0.3 | 96.5% |

- Tuned UCB had the lowest regret at 2,000 rounds. At 10,000 rounds its lead over Thompson sampling is within the margin of error.
- Thompson sampling needs no tuning and was the more reliable at identifying the best ad after 10,000 rounds.
- UCB depends heavily on its exploration setting: with the textbook value it was only slightly better than random at 2,000 rounds.

![Cumulative regret](artifacts/charts/regret.png)

## Setup (Windows PowerShell, Python 3.12)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --no-cache-dir -r requirements.txt
```

The environment takes about 0.9 GB. `--no-cache-dir` keeps pip from storing extra copies on C:.

## Use

```powershell
.venv\Scripts\python -m streamlit run app\dashboard.py    # dashboard
.venv\Scripts\python -m pytest                            # tests
.venv\Scripts\python scripts\run_experiments.py           # tuning, evaluation, charts, saved policy
.venv\Scripts\python scripts\build_notebook.py            # data analysis notebook
.venv\Scripts\python scripts\build_documents.py           # report and slides
```

Use the selection component from Python (run from this folder):

```python
import sys; sys.path.insert(0, "src")
from adbandit.recommender import AdRecommender

agent = AdRecommender.load("artifacts/thompson_policy.json")
ad = agent.recommend()
agent.feedback(ad, clicked=True)
```

## Contents

| Path | Contents |
|---|---|
| `app/dashboard.py` | Streamlit dashboard |
| `src/adbandit/` | Strategies, simulator, experiment settings, data checks, saved-policy component |
| `scripts/` | Rebuild every result and document |
| `notebooks/01_data_analysis.ipynb` | Executed data analysis |
| `artifacts/` | Result tables, charts, tuned parameters, saved policy |
| `reports/` | Technical report, slides, demo script |
| `data/` | Supplied CSV and data dictionary |
| `tests/` | Automated tests |

## Reproducibility

Parameters were chosen on seeds 10000-10199 and strategies compared on seeds 0-199. The same list of seeds always gives the same results. Changing the number of runs changes every run's random choices, so a 50-run average is not a subset of a 200-run average.
