# Home Credit: first logistic regression

An executed, English-language notebook for the AI and Finance group project.
It estimates the probability of the dataset's **payment-difficulty outcome** using
eleven application-time features. This is the supervised baseline agreed during
planning; it uses logistic regression rather than linear regression.

## Open the delivered notebook

Open `premier_modele.ipynb` in VS Code or Jupyter. Its saved outputs include the
data checks, metrics, figures and coefficients. Individual held-out records are
hidden in the public notebook. To inspect the three examples locally, set
`SHOW_INDIVIDUAL_EXAMPLES = True` in section 8 and run that cell. Their CSV stays
local and is excluded from Git.

A local Python environment was prepared in `.venv/` for the original working
folder. A fresh clone needs the setup below. Select `.venv/bin/python` as the
notebook interpreter to rerun it. Python 3.12.16 was used for the included run;
the main dependencies are pinned in `requirements.txt`.
All installed package versions are listed in `results/environment-freeze.txt`.

## Recreate the environment on another PC

Use Python 3.12 or later. From this directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Open the notebook and select that interpreter. To execute without a notebook UI:

```bash
python -m ipykernel install --prefix .venv --name home-credit-local
JUPYTER_PATH="$PWD/.venv/share/jupyter" jupyter execute premier_modele.ipynb --inplace --kernel_name=home-credit-local --timeout=900
```

### Google Colab

Upload `premier_modele.ipynb`, select a CPU runtime and run the cells in order.
The notebook downloads the public data when no local copy is present and installs
core packages only if they are missing. No Google Drive mount, Kaggle credentials
or private files are needed for the configured mirror.

The saved outputs were produced locally, not in a live Colab session. Colab uses
its available compatible package versions, which the notebook records. Use the
pinned local environment for the closest reproduction of the delivered results.

## Data and provenance

- Original source: [Home Credit Default Risk, Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data).
- Downloaded table: [public mirror, `application_tr.csv`](https://huggingface.co/datasets/jamirc/home_credit_default_risk/blob/main/application_tr.csv).
- Column definitions: [mirrored original dictionary](https://huggingface.co/datasets/jamirc/home_credit_default_risk/blob/main/HomeCredit_columns_description.csv).
- Pinned mirror revision: `84ffcf43ebdc369933b3d95ea950c8221d3117d5`.
- Download size: 165,448,797 bytes, about 158 MiB.
- SHA-256: `3a230e819e297d7045bbfefdb2d9afa4afef1ab3a8a4bd039c1d3497cb67cb50`.
- Verified shape: **307,511 application records and 122 raw columns**.

The cache is `data/application_train.csv`. The notebook prefers an existing local
`application_train.csv` or `application_tr.csv`, first in `data/`, then in the
notebook directory. A supplied local file must pass the same schema, row-count,
identifier and target checks. The downloaded mirror must also match the pinned
checksum. A failed download raises an error; it never substitutes synthetic data.
`data/source.json` records the selected source and actual file fingerprint.

The mirror is an unofficial copy. Consult the original competition terms before
redistributing data; no new licence is inferred from the mirror. Raw CSV data and
the local environment are excluded by this folder's `.gitignore`. This project
does not upload data or publish anything.

### Target and inputs

`TARGET = 1` denotes a payment delayed by more than an unspecified number of days
on at least one of an unspecified number of early instalments. `TARGET = 0` means
all other cases under that definition, not guaranteed lifetime repayment.

The eleven inputs are age, employment duration, reported income, credit amount,
annuity, credit/income and annuity/income ratios, income type, housing situation,
car ownership and real-estate ownership. Monetary values stay in source units;
there is no KRW conversion or assumed monthly income/annuity convention.

Positive employment-day values, including the `365243` sentinel, become missing.
Non-positive income produces missing ratios. Numeric values are median-imputed
and standardised; categories are imputed and one-hot encoded. All fitted
preprocessing uses only the training partition.

## Included results

Executed locally on **17 November 2026, Asia/Seoul**. The fixed, stratified split
uses seed 42: **246,008 training records and 61,503 test records**. The test
payment-difficulty prevalence is **8.073%**.

| Metric on the test set | Constant reference | Logistic regression |
|---|---:|---:|
| ROC-AUC, higher is better | 0.500000 | 0.619149 |
| Average precision, higher is better | 0.080728 | 0.118956 |
| Brier score, lower is better | 0.074211 | 0.073229 |
| Log loss, lower is better | 0.280543 | 0.274153 |
| Precision at threshold 0.5 | 0.000000 | 0.000000 |
| Recall at threshold 0.5 | 0.000000 | 0.000000 |

The model converged and improves ranking and probability scores modestly over a
constant prediction. **ROC-AUC 0.619 is not 61.9% accuracy.** At threshold 0.5,
the model flags no records and misses all 4,965 test payment difficulties. A
classifier that always predicts zero would appear about 91.9% accurate here,
which illustrates why accuracy alone would be misleading.

The threshold is illustrative, not a lending policy. It was not tuned on test
outcomes. The calibration plot is a diagnostic, not independent proof that the
probabilities are reliable for a new population. No class weighting, oversampling,
hyperparameter search or test-based feature selection is used.

## Saved outputs and checks

- `results/metrics.csv`: measured scores for both models.
- `results/diagnostics.png`: ROC, precision-recall, calibration and confusion matrix.
- `results/coefficients.csv` and `results/coefficients.png`: fitted associations.
- `results/calibration.csv`: predicted and observed rates in calibration bins.
- `results/test_examples.csv`: three reproducibly selected test examples, generated locally and excluded from Git.
- `results/run_summary.json`: source, versions, split, convergence and check results.
- `results/environment-freeze.txt`: complete local package versions.

Every code cell has been executed. Embedded checks cover unique application IDs,
a non-missing binary target, disjoint train/test IDs, training-only numeric
imputation, employment sentinels, zero-income ratios, finite probabilities,
missing inputs and unseen categories. There were no notebook errors or model
convergence warnings. IDs identify application records; identity separation
beyond the identifiers supplied by the dataset cannot be established here.

## Interpretation and next version

Coefficients are conditional associations, not causal effects. Numeric
coefficients describe one training-standard-deviation increases after imputation;
category coefficients compare with the omitted reference shown in the notebook.
Ownership flags do not measure asset values, mortgages or total net wealth.

This first version has no actual monthly current-account balances or detailed
repayment-history aggregates. It is not specific to student loans or South Korea,
and it does not score the fictional won-denominated profiles from planning.

The next version can add a small set of pre-application repayment-history
aggregates. Reserve a validation partition before choosing new features,
parameters or a decision threshold, and retain an untouched test partition.
