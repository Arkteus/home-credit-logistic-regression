"""Version 2: HELOC linear and logistic regression (M1 to M5).

From the repository root: python heloc/run_experiment.py
Install the repository requirements first. The script fetches the pinned HELOC
dataset if necessary, chooses a stage on validation and writes aggregate test
metrics and figures. The recorded experiment chose M4 for both methods.
The local HTML report is generated when its template is available.
For the initial Home Credit baseline, run python v1_home_credit.py.
"""

import argparse
import base64
import hashlib
import html
import json
import os
import platform
import time
import urllib.request
import warnings
from datetime import datetime
from pathlib import Path
from string import Template
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 20261203
BOOTSTRAPS = 1000
AUC_TOLERANCE = 0.005
REVISION = "5b0711276993e89795c1143cbb54c89067b495f4"
SOURCE_URL = (
    "https://raw.githubusercontent.com/gianluigilopardo/HELOC-Credit-Approval/"
    f"{REVISION}/heloc_dataset_v1.csv"
)
EXPECTED_TEXT_SHA256 = "f66d77f4e4e27c11205ba6258008f5e071f1f09724f4893e9ff2840a4e99f259"
FEATURE_ORDER = [
    "ExternalRiskEstimate",
    "NetFractionRevolvingBurden",
    "PercentTradesNeverDelq",
    "AverageMInFile",
    "MSinceMostRecentDelq",
]
FEATURE_LABELS = [
    "External risk estimate",
    "Revolving-credit utilisation",
    "Accounts never delinquent (%)",
    "Average credit-file age",
    "Months since last delinquency",
]
CONDITION_FLAG = "MSinceMostRecentDelq_condition_not_met"
FAMILIES = {"linear": "Linear regression", "logistic": "Logistic regression"}
COLOURS = {"linear": "#b87418", "logistic": "#1769aa"}
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def canonical_csv(body):
    """Fingerprint text consistently across Windows and Unix line endings."""
    return (body.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").rstrip("\n") + "\n").encode("utf-8")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def encode_target(series):
    if series.isna().any() or set(series.unique()) != {"Good", "Bad"}:
        raise ValueError("RiskPerformance must contain exactly Good and Bad, with no missing labels.")
    return series.map({"Good": 0, "Bad": 1}).astype("int8")


def load_data(csv_path=None):
    DATA.mkdir(parents=True, exist_ok=True)
    path = csv_path if csv_path is not None else DATA / "heloc_dataset_v1.csv"
    if csv_path is not None and not path.is_file():
        raise FileNotFoundError(f"HELOC CSV not found: {path}")
    if path.exists():
        body = canonical_csv(path.read_bytes())
    else:
        print("Downloading the pinned public HELOC mirror...", flush=True)
        request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "HELOC-course-study/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body = canonical_csv(response.read())
        except OSError as exc:
            raise RuntimeError("Download failed. Obtain the pinned CSV and place it in heloc/data/; no substitute data will be used.") from exc
        if hashlib.sha256(body).hexdigest() != EXPECTED_TEXT_SHA256:
            raise ValueError("The downloaded HELOC file does not match the pinned text checksum.")
        partial = path.with_suffix(".csv.part")
        partial.write_bytes(body)
        partial.replace(path)
    digest = hashlib.sha256(body).hexdigest()
    if digest != EXPECTED_TEXT_SHA256:
        raise ValueError("The cached HELOC file does not match the pinned text checksum.")
    from io import BytesIO

    raw = pd.read_csv(BytesIO(body))
    if raw.shape != (10459, 24) or not set(FEATURE_ORDER + ["RiskPerformance"]).issubset(raw.columns):
        raise ValueError("Expected the original 10,459-row, 24-column HELOC schema.")
    encode_target(raw["RiskPerformance"])
    predictors = raw.drop(columns="RiskPerformance")
    predictors.apply(pd.to_numeric, errors="raise")
    empty = predictors.eq(-9).all(axis=1)
    usable = raw.loc[~empty]
    clean = usable.drop_duplicates().copy()
    if len(clean) != 9870:
        raise ValueError(f"Expected 9,870 cleaned records, found {len(clean):,}.")
    full_vectors = pd.util.hash_pandas_object(clean.drop(columns="RiskPerformance"), index=False)
    if not full_vectors.is_unique:
        raise ValueError("Repeated full predictor vectors need review before splitting.")
    audit = {
        "raw_rows": len(raw), "raw_columns": len(raw.columns),
        "removed_all_missing": int(empty.sum()),
        "removed_exact_duplicates": len(usable) - len(clean),
        "clean_rows": len(clean),
        "labels": {str(k): int(v) for k, v in clean.RiskPerformance.value_counts().items()},
        "special_counts": {name: {str(code): int((clean[name] == code).sum()) for code in [-7, -8, -9]} for name in FEATURE_ORDER},
    }
    source = {
        "name": "FICO Explainable Machine Learning Challenge, HELOC",
        "mirror_url": SOURCE_URL, "mirror_revision": REVISION,
        "sha256": digest, "checksum_normalisation": "UTF-8, LF line endings, one final newline",
        "cached_bytes": len(body), "target": "Bad=1; Good=0",
        "target_definition": "90+ day delinquency at least once within 24 months after opening",
        "documentation": "https://aix360.readthedocs.io/en/latest/datasets.html#heloc-dataset",
    }
    write_json(DATA / "source.json", source)
    return clean, audit, source


def make_features(frame, stage):
    names = FEATURE_ORDER[:stage]
    out = frame[names].astype(float).copy()
    for name in names:
        special = set(out.loc[out[name] < 0, name])
        if not special.issubset({-7.0, -8.0, -9.0}):
            raise ValueError(f"Unknown negative code in {name}: {special}")
        if name != "MSinceMostRecentDelq" and -7.0 in special:
            raise ValueError(f"Unexpected condition-not-met code in {name}; review the dictionary.")
    if stage == 5:
        out[CONDITION_FLAG] = out["MSinceMostRecentDelq"].eq(-7).astype(float)
    out[names] = out[names].mask(out[names] < 0)
    return out


def fit_model(frame, y, family, stage):
    estimator = LinearRegression() if family == "linear" else LogisticRegression(C=1.0, max_iter=2000, class_weight=None, solver="lbfgs")
    pipeline = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), estimator)
    x = make_features(frame, stage)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipeline.fit(x, y)
    np.testing.assert_allclose(pipeline.named_steps["simpleimputer"].statistics_, x.median().to_numpy())
    if not np.isfinite(pipeline[-1].coef_).all():
        raise ValueError("Non-finite fitted coefficients.")
    return pipeline


def predict_score(model, frame, family, stage):
    x = make_features(frame, stage)
    score = model.predict(x) if family == "linear" else model.predict_proba(x)[:, list(model.classes_).index(1)]
    if not np.isfinite(score).all():
        raise ValueError("Non-finite predictions.")
    if family == "logistic" and not ((score >= 0) & (score <= 1)).all():
        raise ValueError("Logistic probabilities must be between zero and one.")
    return score


def metrics(y, score):
    score = np.asarray(score, dtype=float)
    probability = np.clip(score, 0, 1)
    decision = score >= 0.5
    return {
        "roc_auc": float(roc_auc_score(y, score)),
        "average_precision": float(average_precision_score(y, score)),
        "brier": float(brier_score_loss(y, probability)),
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "rmse_raw": float(np.sqrt(mean_squared_error(y, score))),
        "mae_raw": float(mean_absolute_error(y, score)),
        "r2_raw": float(r2_score(y, score)),
        "outside_01": float(((score < 0) | (score > 1)).mean()),
        "raw_min": float(score.min()), "raw_max": float(score.max()),
        "precision_05": float(precision_score(y, decision, zero_division=0)),
        "recall_05": float(recall_score(y, decision, zero_division=0)),
    }


def choose_stage(rows):
    best_auc = max(row["roc_auc"] for row in rows)
    eligible = [row for row in rows if row["roc_auc"] >= best_auc - AUC_TOLERANCE]
    return min(eligible, key=lambda row: row["stage"])["stage"]


def bootstrap_auc(y, scores, repetitions=BOOTSTRAPS):
    y = np.asarray(y)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(SEED)
    draws = {name: [] for name in scores}
    for _ in range(repetitions):
        index = np.r_[rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)]
        for name, score in scores.items():
            draws[name].append(roc_auc_score(y[index], np.asarray(score)[index]))
    intervals = {name: np.quantile(values, [0.025, 0.975]).tolist() for name, values in draws.items()}
    gains = {}
    for family in FAMILIES:
        difference = np.asarray(draws[f"{family}_selected"]) - draws[f"{family}_M1"]
        gains[family] = np.quantile(difference, [0.025, 0.975]).tolist()
    return intervals, gains


def self_checks():
    fixture = pd.DataFrame({name: [60.0, 70.0] for name in FEATURE_ORDER})
    fixture["ExternalRiskEstimate"] = [70, -9]
    fixture["NetFractionRevolvingBurden"] = [-8, 30]
    fixture["MSinceMostRecentDelq"] = [-7, 24]
    original = fixture.copy(deep=True)
    one = make_features(fixture, 1)
    five = make_features(fixture, 5)
    assert one.shape[1] == 1 and np.isnan(one.iloc[1, 0])
    assert np.isnan(five.loc[0, "MSinceMostRecentDelq"]) and five.loc[0, CONDITION_FLAG] == 1
    assert five.loc[1, "MSinceMostRecentDelq"] == 24 and five.loc[1, CONDITION_FLAG] == 0
    assert np.isnan(five.loc[0, "NetFractionRevolvingBurden"])
    pd.testing.assert_frame_equal(fixture, original)
    try:
        encode_target(pd.Series(["Good", "Bad", "Unknown"]))
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown target labels must be rejected.")
    assert choose_stage([{"stage": 1, "roc_auc": .77}, {"stage": 2, "roc_auc": .774}]) == 1
    example = metrics([0, 1, 1], [-.2, .7, 1.2])
    assert np.isclose(example["outside_01"], 2 / 3)
    identical = {f"{f}_{suffix}": np.array([.1, .2, .7, .9]) for f in FAMILIES for suffix in ["M1", "selected"]}
    _, gains = bootstrap_auc([0, 0, 1, 1], identical, repetitions=20)
    assert gains["linear"] == [0.0, 0.0] and gains["logistic"] == [0.0, 0.0]


def save_figure(fig, name):
    fig.savefig(RESULTS / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figures(validation_frame, y_validation, validation_models, rows, selected, final_records, y_test, baseline):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "axes.labelcolor": "#183249", "text.color": "#183249",
    })
    x = validation_frame.ExternalRiskEstimate.where(validation_frame.ExternalRiskEstimate >= 0)
    binned = pd.DataFrame({"score": x, "outcome": np.asarray(y_validation)}).dropna()
    binned["band"] = pd.qcut(binned.score, 10, duplicates="drop")
    empirical = binned.groupby("band", observed=True).agg(score=("score", "mean"), rate=("outcome", "mean"), n=("outcome", "size"))
    n, p, z = empirical.n, empirical.rate, 1.96
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    grid = np.linspace(x.min(), x.max(), 250)
    fig, axis = plt.subplots(figsize=(8.2, 4.9), layout="constrained")
    for family, colour in COLOURS.items():
        score = predict_score(validation_models[(family, 1)], pd.DataFrame({FEATURE_ORDER[0]: grid}), family, 1)
        axis.plot(grid, score, color=colour, linewidth=2.4, label=FAMILIES[family])
    axis.errorbar(empirical.score, empirical.rate, yerr=[p - (centre - half), (centre + half) - p], fmt="o", color="#183249", capsize=3, label="Observed validation rate (95% Wilson CI)")
    axis.axhline(0, color="#a6b4bf", linestyle=":")
    axis.axhline(1, color="#a6b4bf", linestyle=":")
    axis.set(title="M1: one input, two fitted functions", xlabel="ExternalRiskEstimate (not the 300-850 FICO score)", ylabel="Raw linear score / logistic probability")
    axis.legend(fontsize=8)
    axis.grid(alpha=.12)
    save_figure(fig, "single_feature.png")

    for metric, title, ylabel, filename in [
        ("roc_auc", "Does the next variable improve ranking?", "Validation ROC-AUC (higher is better)", "validation_auc.png"),
        ("brier", "Does the next variable improve probability scores?", "Validation Brier score (lower is better)", "validation_brier.png"),
    ]:
        fig, axis = plt.subplots(figsize=(7.2, 4.6), layout="constrained")
        for family, colour in COLOURS.items():
            points = [row for row in rows if row["family"] == family]
            values = [row[metric] for row in points]
            label = FAMILIES[family] + (" (clipped for Brier)" if family == "linear" and metric == "brier" else "")
            axis.plot(range(1, 6), values, "o-", color=colour, linewidth=2, label=label)
            chosen = selected[family]
            axis.scatter([chosen], [values[chosen - 1]], color=colour, marker="*", s=190, zorder=4)
        axis.set(xticks=range(1, 6), xticklabels=[f"M{i}" for i in range(1, 6)], xlabel="Cumulative feature stage (* selected on validation)", ylabel=ylabel, title=title)
        axis.legend(fontsize=8)
        axis.grid(alpha=.15)
        save_figure(fig, filename)

    fig_roc, ax_roc = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    fig_cal, ax_cal = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    calibration_rows = []
    for record in final_records:
        if record["role"] == "selected" and record["stage"] == 1:
            continue
        family, stage, score = record["family"], record["stage"], record["score"]
        label = f"{FAMILIES[family]} M{stage}"
        style = "--" if record["role"] == "M1" else "-"
        fpr, tpr, _ = roc_curve(y_test, score)
        ax_roc.plot(fpr, tpr, linestyle=style, color=COLOURS[family], label=f"{label}: {record['metrics']['roc_auc']:.3f}")
        observed, predicted = calibration_curve(y_test, np.clip(score, 0, 1), n_bins=10, strategy="quantile")
        ax_cal.plot(predicted, observed, marker="o", linestyle=style, color=COLOURS[family], label=label + (" (clipped)" if family == "linear" else ""))
        calibration_rows.extend({"family": family, "stage": stage, "mean_prediction": float(a), "observed_rate": float(b)} for a, b in zip(predicted, observed))
    ax_roc.plot([0, 1], [0, 1], ":", color="#81929f", label="Constant reference: 0.500")
    ax_roc.set(title="Final test: discrimination", xlabel="False positive rate", ylabel="True positive rate")
    ax_roc.legend(fontsize=8)
    ax_cal.plot([0, 1], [0, 1], ":", color="#81929f", label="Perfect calibration")
    ax_cal.scatter([baseline], [np.mean(y_test)], color="#81929f", marker="s", label="Constant reference")
    ax_cal.set(title="Final test: probability calibration", xlabel="Mean predicted probability / clipped score", ylabel="Observed Bad outcome rate", xlim=(0, 1), ylim=(0, 1))
    ax_cal.legend(fontsize=8)
    ax_roc.grid(alpha=.12)
    ax_cal.grid(alpha=.12)
    save_figure(fig_roc, "test_roc.png")
    save_figure(fig_cal, "test_calibration.png")
    pd.DataFrame(calibration_rows).to_csv(RESULTS / "calibration.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for axis, family in zip(axes, FAMILIES):
        record = next(r for r in final_records if r["family"] == family and r["role"] == "selected")
        matrix = confusion_matrix(y_test, record["score"] >= .5, labels=[0, 1])
        ConfusionMatrixDisplay(matrix, display_labels=["Good", "Bad"]).plot(ax=axis, cmap="Blues", colorbar=False, values_format="d")
        axis.set_title(f"{FAMILIES[family]} M{record['stage']}\nThreshold = 0.5", fontsize=11)
    save_figure(fig, "test_confusion.png")


def image_uri(filename):
    encoded = base64.b64encode((RESULTS / filename).read_bytes()).decode("ascii")
    return "data:image/png;base64," + encoded


def html_table(frame, formats=None):
    return frame.to_html(index=False, border=0, classes="data-table", escape=True, formatters=formats or {})


def build_report(summary, validation_rows, final_records, coefficient_rows, validation_models):
    selected = summary["selected_stages"]
    final = {family: next(r for r in final_records if r["family"] == family and r["role"] == "selected") for family in FAMILIES}
    m1_auc = next(r["metrics"]["roc_auc"] for r in final_records if r["family"] == "logistic" and r["role"] == "M1")
    summaries = []
    for family in FAMILIES:
        item = final[family]
        low, high = summary["bootstrap"]["gain_ci"][family]
        base = next(r for r in final_records if r["family"] == family and r["role"] == "M1")
        difference = item["metrics"]["roc_auc"] - base["metrics"]["roc_auc"]
        conclusion = "gain compatible avec zéro" if low <= 0 <= high else ("gain positif sur cet échantillon" if low > 0 else "dégradation sur cet échantillon")
        summaries.append(
            f"<li><strong>{'Linéaire' if family == 'linear' else 'Logistique'} :</strong> M{selected[family]} retenu sur la validation ; "
            f"AUC finale <strong>{item['metrics']['roc_auc']:.3f}</strong>, écart à M1 de {100 * difference:+.2f} points "
            f"(IC 95 % : {100 * low:+.2f} à {100 * high:+.2f}). Conclusion : {conclusion}.</li>"
        )
    stage_frame = pd.DataFrame([
        {"Stage": f"M{i}", "Added input": FEATURE_LABELS[i-1], "Source field": name, "Input variables": i, "Encoded columns": i + (i == 5)}
        for i, name in enumerate(FEATURE_ORDER, 1)
    ])
    validation_frame = pd.DataFrame([
        {"Model": FAMILIES[r["family"]], "Stage": f"M{r['stage']}", "AUC": r["roc_auc"], "Delta vs M1": r["roc_auc"] - next(a["roc_auc"] for a in validation_rows if a["family"] == r["family"] and a["stage"] == 1),
         "AP": r["average_precision"], "Brier*": r["brier"], "Log loss*": r["log_loss"], "RMSE raw": r["rmse_raw"], "R2 raw": r["r2_raw"], "Selected": "Yes" if r["stage"] == selected[r["family"]] else ""}
        for r in validation_rows
    ])
    final_rows = []
    for record in final_records:
        if record["role"] == "selected" and record["stage"] == 1:
            continue
        ci = summary["bootstrap"]["auc_ci"][f"{record['family']}_{record['role']}"]
        item = record["metrics"]
        final_rows.append({"Model": f"{FAMILIES[record['family']]} M{record['stage']}", "AUC": item["roc_auc"], "95% AUC CI": f"{ci[0]:.3f} to {ci[1]:.3f}", "AP": item["average_precision"], "Brier*": item["brier"], "Log loss*": item["log_loss"], "Precision t=.5": item["precision_05"], "Recall t=.5": item["recall_05"]})
    baseline = summary["test_constant_reference"]
    final_rows.append({"Model": "Constant reference", "AUC": baseline["roc_auc"], "95% AUC CI": "0.500 to 0.500", "AP": baseline["average_precision"], "Brier*": baseline["brier"], "Log loss*": baseline["log_loss"], "Precision t=.5": baseline["precision_05"], "Recall t=.5": baseline["recall_05"]})
    raw_frame = pd.DataFrame([
        {"Model": FAMILIES[f] + f" M{selected[f]}", "RMSE raw": final[f]["metrics"]["rmse_raw"], "MAE raw": final[f]["metrics"]["mae_raw"], "R2 raw": final[f]["metrics"]["r2_raw"],
         "Minimum raw score": final[f]["metrics"]["raw_min"], "Maximum raw score": final[f]["metrics"]["raw_max"], "Outside [0,1]": f"{final[f]['metrics']['outside_01']:.2%}"}
        for f in FAMILIES
    ])
    split_frame = pd.DataFrame([
        {"Partition": name, "Records": item["rows"], "Bad outcomes": item["positives"], "Bad share": f"{item['prevalence']:.2%}"}
        for name, item in summary["splits"].items()
    ])
    float_formats = {column: lambda value: f"{value:.4f}" for frame in [validation_frame, pd.DataFrame(final_rows), raw_frame] for column in frame.select_dtypes(include="number").columns}
    equations = []
    for family in FAMILIES:
        pipeline = validation_models[(family, 1)]
        intercept = float(pipeline[-1].intercept_) if family == "linear" else float(pipeline[-1].intercept_[0])
        beta = float(np.asarray(pipeline[-1].coef_).ravel()[0])
        text = f"{intercept:.4f} {beta:+.4f} × z"
        equations.append(f"<p><strong>{FAMILIES[family]} M1:</strong> <code>{('score = ' + text) if family == 'linear' else ('p(Bad) = sigmoid(' + text + ')')}</code></p>")
    coefficient_tables = []
    for family in FAMILIES:
        frame = pd.DataFrame([r for r in coefficient_rows if r["family"] == family and r["role"] == "selected"])
        frame = frame[["feature", "coefficient_standardised", "coefficient_source_unit"]].rename(columns={"feature": "Encoded feature", "coefficient_standardised": "Per training SD", "coefficient_source_unit": "Per source unit"})
        coefficient_tables.append(f"<h3>{FAMILIES[family]} M{selected[family]}</h3><div class='table-wrap'>{html_table(frame, {'Per training SD': lambda v: f'{v:.4f}', 'Per source unit': lambda v: f'{v:.5f}'})}</div>")
    values = {
        "date": datetime.fromisoformat(summary["generated_at_seoul"]).strftime("%d/%m/%Y à %H:%M"),
        "m1_summary": f"Le score seul (M1) atteint une AUC de {m1_auc:.3f} sur le test pour les deux familles. Le classement initial est donc déjà informatif ; les ajouts doivent démontrer un apport supplémentaire.",
        "bounds_summary": f"La linéaire retenue produit {final['linear']['metrics']['outside_01']:.2%} de scores hors de [0,1], entre {final['linear']['metrics']['raw_min']:.3f} et {final['linear']['metrics']['raw_max']:.3f}. La logistique conserve naturellement ses sorties entre 0 et 1. Leurs classements sont proches, mais les sorties ne s'interprètent pas de la même façon.",
        "summary_points": "".join(summaries), "stage_table": html_table(stage_frame),
        "split_table": html_table(split_frame),
        "validation_table": html_table(validation_frame, float_formats),
        "test_table": html_table(pd.DataFrame(final_rows), float_formats),
        "raw_table": html_table(raw_frame, float_formats),
        "equations": "".join(equations), "coefficient_tables": "".join(coefficient_tables),
        "source_url": html.escape(SOURCE_URL), "sha256": EXPECTED_TEXT_SHA256,
        "versions": html.escape(json.dumps(summary["versions"], indent=2)),
        "seed": str(SEED), "bootstraps": str(BOOTSTRAPS),
        "elapsed": f"{summary['elapsed_seconds']:.1f}",
        "single_feature": image_uri("single_feature.png"),
        "validation_auc": image_uri("validation_auc.png"),
        "validation_brier": image_uri("validation_brier.png"),
        "test_roc": image_uri("test_roc.png"),
        "test_calibration": image_uri("test_calibration.png"),
        "test_confusion": image_uri("test_confusion.png"),
    }
    template = Template((ROOT / "report_template.html").read_text(encoding="utf-8"))
    (ROOT / "rapport.html").write_text(template.substitute(values), encoding="utf-8")


def main(results_only=False, csv_path=None):
    start = time.perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    self_checks()
    clean, audit, source = load_data(csv_path)
    y = encode_target(clean.RiskPerformance)
    trainval, test = train_test_split(clean.index, test_size=.2, stratify=y, random_state=SEED)
    train, validation = train_test_split(trainval, test_size=.25, stratify=y.loc[trainval], random_state=SEED)
    partitions = {"Training": train, "Validation": validation, "Test": test}
    assert all(set(a).isdisjoint(b) for i, a in enumerate(partitions.values()) for b in list(partitions.values())[i+1:])
    assert set(np.concatenate(list(partitions.values()))) == set(clean.index)
    print(f"Data checked: {len(clean):,} records; train={len(train):,}, validation={len(validation):,}, test={len(test):,}.", flush=True)

    rows, validation_models = [], {}
    with threadpool_limits(limits=2):
        for stage in range(1, 6):
            for family in FAMILIES:
                model = fit_model(clean.loc[train], y.loc[train], family, stage)
                validation_models[(family, stage)] = model
                score = predict_score(model, clean.loc[validation], family, stage)
                row = {"family": family, "stage": stage, "input_count": stage, "encoded_columns": make_features(clean.loc[train], stage).shape[1], **metrics(y.loc[validation], score)}
                rows.append(row)
                print(f"Validation {family:8s} M{stage}: AUC={row['roc_auc']:.4f}, Brier={row['brier']:.4f}", flush=True)
        selected = {family: choose_stage([r for r in rows if r["family"] == family]) for family in FAMILIES}
        print("Feature choices locked using validation only:", selected, flush=True)
        validation_constant = metrics(y.loc[validation], np.full(len(validation), float(y.loc[train].mean())))

        # Test outcomes are first evaluated after both feature choices are locked.
        final_records, coefficient_rows = [], []
        for family in FAMILIES:
            for role, stage in [("M1", 1), ("selected", selected[family])]:
                model = fit_model(clean.loc[trainval], y.loc[trainval], family, stage)
                score = predict_score(model, clean.loc[test], family, stage)
                final_records.append({"family": family, "role": role, "stage": stage, "score": score, "metrics": metrics(y.loc[test], score), "confusion_05": confusion_matrix(y.loc[test], score >= .5, labels=[0, 1]).tolist()})
                pipeline_scaler = model.named_steps["standardscaler"]
                beta = np.asarray(model[-1].coef_).ravel()
                for name, value, scale in zip(make_features(clean.loc[trainval], stage).columns, beta, pipeline_scaler.scale_):
                    coefficient_rows.append({"family": family, "role": role, "stage": stage, "feature": name, "coefficient_standardised": float(value), "coefficient_source_unit": float(value / scale)})
        print("Computing 1,000 paired stratified bootstrap draws on the fixed test predictions...", flush=True)
        prediction_map = {f"{r['family']}_{r['role']}": r["score"] for r in final_records}
        auc_ci, gain_ci = bootstrap_auc(y.loc[test], prediction_map)

    splits = {
        name: {"rows": len(index), "positives": int(y.loc[index].sum()), "prevalence": float(y.loc[index].mean()), "row_index_sha256": hashlib.sha256(np.sort(np.asarray(index, dtype="int64")).tobytes()).hexdigest()}
        for name, index in partitions.items()
    }
    baseline = float(y.loc[trainval].mean())
    summary = {
        "generated_at_seoul": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__},
        "source": source, "data_audit": audit, "seed": SEED, "feature_order": FEATURE_ORDER,
        "splits": splits, "selection_rule": "Smallest cumulative stage within 0.005 AUC of its family's best validation AUC",
        "selected_stages": selected, "final_refit_records": len(trainval),
        "validation_constant_reference": validation_constant,
        "test_constant_reference": metrics(y.loc[test], np.full(len(test), baseline)),
        "test_models": [{key: value for key, value in record.items() if key != "score"} for record in final_records],
        "bootstrap": {"draws": BOOTSTRAPS, "seed": SEED, "method": "paired stratified percentile bootstrap, fixed fitted models", "auc_ci": auc_ci, "gain_ci": gain_ci},
        "checks": {"source_checksum": True, "schema_and_labels": True, "clean_cohort": True, "unique_full_vectors": True, "disjoint_splits": True, "training_only_imputation": True, "special_value_self_checks": True, "converged_models": True, "finite_predictions": True, "validation_locked_selection": True, "no_record_level_exports": True},
        "elapsed_seconds": time.perf_counter() - start,
    }
    pd.DataFrame(rows).to_csv(RESULTS / "validation_metrics.csv", index=False)
    pd.DataFrame([{"family": r["family"], "role": r["role"], "stage": r["stage"], **r["metrics"]} for r in final_records]).to_csv(RESULTS / "test_metrics.csv", index=False)
    pd.DataFrame(coefficient_rows).to_csv(RESULTS / "coefficients.csv", index=False)
    write_json(RESULTS / "run_summary.json", summary)
    figures(clean.loc[validation], y.loc[validation], validation_models, rows, selected, final_records, y.loc[test], baseline)
    if not results_only and (ROOT / "report_template.html").is_file():
        build_report(summary, rows, final_records, coefficient_rows, validation_models)
        print(f"Report generated: {ROOT / 'rapport.html'}", flush=True)
    for record in final_records:
        if record["role"] == "selected":
            print(f"Final test {record['family']} M{record['stage']}: AUC={record['metrics']['roc_auc']:.4f}, gain CI={gain_ci[record['family']]}", flush=True)
    print(f"Results saved to {RESULTS}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-only", action="store_true", help="Write the metrics and figures without generating HTML.")
    parser.add_argument("--data", type=Path, help="Use a local copy of the pinned HELOC CSV.")
    args = parser.parse_args()
    main(results_only=args.results_only, csv_path=args.data)
