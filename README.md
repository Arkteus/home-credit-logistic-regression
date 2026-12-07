# Forecasting Credit Delinquency Risk

**AI and Finance final project · Group 10**

We estimate the risk of a borrower falling at least 90 days past due within
24 months of opening a home equity line of credit. On the final HELOC test set,
our **four-variable logistic regression (M4)** achieved a **ROC-AUC of 0.7985**,
compared with **0.7756** using the external risk score alone (M1).

| Project version | Code and results |
| --- | --- |
| Final model (HELOC) | [Results below](#final-experiment-heloc) and [Python experiment](heloc/run_experiment.py) |
| Initial prototype (Home Credit) | [Python script](v1_home_credit.py), [executed notebook](premier_modele.ipynb), and [saved metrics](results/metrics.csv) |

## Final experiment (HELOC)

We split 9,870 records into 5,922 for training, 1,974 for validation, and 1,974 for
the final test. Each stage adds one variable to the previous stage. Both methods
use the same split. We fit preprocessing on each training set and select the
model before evaluating it on the final test set.

| Stage | Feature added | Validation AUC, linear | Validation AUC, logistic |
| --- | --- | ---: | ---: |
| M1 | External risk score | 0.7447 | 0.7447 |
| M2 | Revolving credit utilization | 0.7462 | 0.7463 |
| M3 | Share of accounts with no past delinquency | 0.7486 | 0.7491 |
| **M4** | **Average age of credit accounts** | **0.7589** | **0.7599** |
| M5 | Months since the most recent delinquency | 0.7593 | 0.7604 |

We selected M4 for both methods because it was the simplest stage within 0.005
AUC of the best validation result. We refit M1 and M4 on the combined training
and validation sets, then evaluated them on the held-out test set.

| Model | Test ROC-AUC | Missed cases at 0.50 | False alerts at 0.50 |
| --- | ---: | ---: | ---: |
| M1 linear or logistic | 0.7756 | 271 | 293 |
| M4 linear | 0.7970 | 246 | 276 |
| **M4 logistic** | **0.7985** | **248** | **274** |

A lender could use the model to prioritize applications for manual review. At
an illustrative threshold of 0.50, logistic M4 flagged 779 of 1,027 positive test
cases. The evaluation uses a random holdout from
one dataset. Performance on later loans or other borrower populations remains
unverified.

## Reproduce the results

From the root of the repository, use Python 3.12 or later.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python heloc/run_experiment.py --results-only
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it
with `.venv\Scripts\Activate.ps1` in PowerShell. Then run the same install and
experiment commands.

The script downloads the pinned CSV and verifies its checksum. To use a copy
you already downloaded, run `python heloc/run_experiment.py --results-only
--data /path/to/heloc_dataset_v1.csv`. The script writes the following files in
`heloc/results/`.

| Output | Contents |
| --- | --- |
| `validation_metrics.csv` | M1 to M5 results for both methods |
| `test_metrics.csv` | M1 and selected model results on the held-out test set |
| `run_summary.json` | Data fingerprint, splits, model selection, and confidence intervals |
| `test_roc.png`, `test_calibration.png`, `test_confusion.png` | Model diagnostics |

## Initial experiment (Home Credit)

To reproduce the original Home Credit experiment, run `python v1_home_credit.py`.
Its dataset and target differ from HELOC's. The prototype achieved a test AUC of
0.6191 and flagged zero of the 4,965 recorded payment-difficulty cases at a 0.50
threshold. The [original README](https://github.com/Arkteus/home-credit-logistic-regression/blob/b318924a497b51c466c6a5577d7718f50bd40d62/README.md)
preserves the notebook setup and dataset details.

## Data sources

- FICO HELOC Explainable Machine Learning Challenge. [Target documentation](https://aix360.readthedocs.io/en/latest/datasets.html#heloc-dataset) and [CSV mirror used in this experiment](https://raw.githubusercontent.com/gianluigilopardo/HELOC-Credit-Approval/5b0711276993e89795c1143cbb54c89067b495f4/heloc_dataset_v1.csv).
- Home Credit Default Risk. [Original competition data](https://www.kaggle.com/competitions/home-credit-default-risk/data) and [source details for the initial prototype](data/source.json).
