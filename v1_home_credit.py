"""Version 1: Home Credit logistic regression baseline (17 November 2026).

Run `python v1_home_credit.py` after installing the repository requirements.
The script reads data/application_train.csv or downloads the pinned public
mirror on the first run. It prints aggregate test metrics. The original
notebook has the full exploratory analysis. For the final HELOC model and
the M1-M5 comparisons, run `python heloc/run_experiment.py`.
"""

import argparse
import hashlib
import shutil
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, log_loss,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

DATA_PATH = Path(__file__).resolve().parent / "data" / "application_train.csv"
MIRROR_URL = (
    "https://huggingface.co/datasets/jamirc/home_credit_default_risk/resolve/"
    "84ffcf43ebdc369933b3d95ea950c8221d3117d5/application_tr.csv"
)
EXPECTED_SHA256 = "3a230e819e297d7045bbfefdb2d9afa4afef1ab3a8a4bd039c1d3497cb67cb50"
AMOUNTS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"]
NUMERIC = ["AGE_YEARS", "EMPLOYMENT_YEARS", *AMOUNTS, "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO"]
CATEGORICAL = ["NAME_INCOME_TYPE", "NAME_HOUSING_TYPE", "FLAG_OWN_CAR", "FLAG_OWN_REALTY"]


def load_applications(path):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".csv.part")
        print("Downloading the pinned Home Credit application table (165 MB).", flush=True)
        try:
            with urllib.request.urlopen(MIRROR_URL, timeout=60) as response, partial.open("wb") as target:
                shutil.copyfileobj(response, target)
            with partial.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if digest != EXPECTED_SHA256:
                raise ValueError("The downloaded application table has an unexpected checksum.")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    required = ["SK_ID_CURR", "TARGET", "DAYS_BIRTH", "DAYS_EMPLOYED", *AMOUNTS, *CATEGORICAL]
    if len(pd.read_csv(path, nrows=0).columns) != 122:
        raise ValueError("Expected the original 122-column Home Credit application table.")
    raw = pd.read_csv(path, usecols=required)
    if len(raw) != 307_511 or raw.SK_ID_CURR.isna().any() or not raw.SK_ID_CURR.is_unique:
        raise ValueError("Expected 307,511 applications with unique, non-missing identifiers.")
    if set(raw.TARGET.unique()) != {0, 1}:
        raise ValueError("TARGET must contain both binary classes, without missing labels.")
    return raw.set_index("SK_ID_CURR")


def make_features(raw):
    age = pd.to_numeric(raw.DAYS_BIRTH, errors="coerce")
    employment = pd.to_numeric(raw.DAYS_EMPLOYED, errors="coerce")
    features = raw[AMOUNTS].apply(pd.to_numeric, errors="coerce")
    features["AGE_YEARS"] = -age.where(age < 0) / 365.25
    features["EMPLOYMENT_YEARS"] = -employment.where(employment <= 0) / 365.25
    income = features.AMT_INCOME_TOTAL.where(features.AMT_INCOME_TOTAL > 0)
    features["CREDIT_INCOME_RATIO"] = features.AMT_CREDIT / income
    features["ANNUITY_INCOME_RATIO"] = features.AMT_ANNUITY / income
    features = features.replace([np.inf, -np.inf], np.nan)
    categories = raw[CATEGORICAL].astype(object)
    return features[NUMERIC].join(categories.where(categories.notna(), np.nan))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Home Credit application CSV")
    args = parser.parse_args()
    raw = load_applications(args.data)
    x_train, x_test, y_train, y_test = train_test_split(
        make_features(raw), raw.TARGET.astype("int8"), test_size=0.20, stratify=raw.TARGET, random_state=42,
    )
    assert x_train.index.intersection(x_test.index).empty
    numeric_pipeline = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    category_pipeline = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="Unknown", keep_empty_features=True),
        OneHotEncoder(handle_unknown="ignore", drop="first"),
    )
    preprocess = ColumnTransformer([("numeric", numeric_pipeline, NUMERIC), ("categorical", category_pipeline, CATEGORICAL)])
    models = {
        "Constant reference": DummyClassifier(strategy="prior"),
        "Logistic regression": make_pipeline(preprocess, LogisticRegression(C=1, solver="lbfgs", max_iter=2000)),
    }
    print(f"Training records: {len(y_train):,}. Test records: {len(y_test):,}.")
    with threadpool_limits(limits=2), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for name, model in models.items():
            model.fit(x_train, y_train)
            scores = model.predict_proba(x_test)[:, 1]
            decisions = scores >= 0.5
            assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
            print(f"{name}: ROC-AUC={roc_auc_score(y_test, scores):.6f}, "
                  f"AP={average_precision_score(y_test, scores):.6f}, "
                  f"Brier={brier_score_loss(y_test, scores):.6f}, "
                  f"log loss={log_loss(y_test, scores):.6f}")
            print(f"Threshold 0.5: precision={precision_score(y_test, decisions, zero_division=0):.4f}, "
                  f"recall={recall_score(y_test, decisions):.4f}, "
                  f"confusion={confusion_matrix(y_test, decisions, labels=[0, 1]).tolist()}")


if __name__ == "__main__":
    main()
