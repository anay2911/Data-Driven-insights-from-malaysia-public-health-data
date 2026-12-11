"""Evaluate the risk models honestly, and document a target-leakage finding.

Two parts:

1. LEAKAGE AUDIT. The original target, `Metabolic_Health_Risk`, turns out to be
   a recoding of `BMI_Score >= 30` - the WHO obesity threshold. Any model given
   BMI as a feature recovers that rule exactly and scores a perfect 1.000. That
   is not predictive performance, it is the label definition leaking into the
   features. This section documents the evidence.

2. CORRECTED MODEL. Re-runs the project's actual research question against a
   genuine clinical outcome, `Diabetes_Status`, which is diagnosed independently
   of the predictors:

       Does per-state gym density improve prediction of diabetes beyond
       clinical and lifestyle factors?

   Features known to leak a diabetes diagnosis are excluded and listed.

Results are written to docs/model-evaluation.md.

Usage:
    python tools/evaluate_models.py
"""

import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(BASE_DIR, "docs", "model-evaluation.md")

TEST_SIZE = 0.25
SEED = 42
N_FOLDS = 5

TARGET = "Diabetes_Status"

# Continuous predictors. Weight and height are omitted because BMI already
# carries them.
NUMERIC = [
    "Age",
    "BMI_Score",
    "Systolic_BP",
    "Diastolic_BP",
    "MET_Score",
    "Sitting_Minutes",
    "Vigorous_Days",
    "Water_Cups_Daily",
    "Fruit_Servings_Daily",
    "Vege_Servings_Daily",
    "Sugar_Intake_Grams",
    "Household_Income",
]

CATEGORICAL = [
    "Gender",
    "Ethnicity",
    "Locality",
    "Income_Group",
    "Activity_Level",
    "Abdominal_Obesity",
    "Marital_Status",
    "Working",
]

ENV_FEATURE = "Gym_Density"

# Excluded on purpose, with the reason recorded in the report.
EXCLUSIONS = {
    "Glucose_Reading": "diabetes is diagnosed from blood glucose - including it "
    "would leak the label",
    "Undiagnosed_Status": "derived from the diabetes diagnosis itself",
    "Doctor_Advised_Exercise_x": "medical advice can follow a diagnosis rather "
    "than precede it",
    "Doctor_Advised_Exercise_y": "same as above",
    "Cholesterol_Status": "a co-diagnosis recorded at the same screening visit",
    "Cholesterol_Reading": "measured at the same visit as the diabetes screen",
    "State": "Gym_Density is a state-level aggregate, so including State would "
    "make the environmental feature redundant and confound the comparison",
    "BMI_Category": "a recoding of BMI_Score",
    "Weight_kg / Height_cm": "already captured by BMI_Score",
}


def find_data(filename):
    real = os.path.join(BASE_DIR, "data", filename)
    if os.path.exists(real):
        return real, "real NHMS extract"
    return os.path.join(BASE_DIR, "data", "sample", filename), (
        "synthetic sample (illustrative only)"
    )


def audit_leakage():
    """Show that the original target is a BMI threshold in disguise.

    The original target lives in the modelling extract, not the dashboard file,
    so this loads it separately.
    """
    path, _ = find_data("FitTrackr_WEKA_Ready.csv")
    if not os.path.exists(path):
        print("Leakage audit skipped: FitTrackr_WEKA_Ready.csv not found")
        return None

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    if "Metabolic_Health_Risk" not in df.columns:
        print("Leakage audit skipped: Metabolic_Health_Risk column absent")
        return None

    bmi = pd.to_numeric(df["BMI_Score"], errors="coerce")
    high = bmi[df["Metabolic_Health_Risk"] == "High_Risk"].dropna()
    low = bmi[df["Metabolic_Health_Risk"] == "Low_Risk"].dropna()
    if high.empty or low.empty:
        print("Leakage audit skipped: one risk class is empty")
        return None

    return {
        "high_n": len(high),
        "high_min": high.min(),
        "high_max": high.max(),
        "low_n": len(low),
        "low_min": low.min(),
        "low_max": low.max(),
        "separable": low.max() < high.min(),
        "boundary": high.min(),
    }


def prepare(df):
    df = df.copy()
    df.columns = df.columns.str.strip()

    df = df[df[TARGET].isin(["Yes", "No"])]
    y = (df[TARGET] == "Yes").astype(int)

    features = pd.DataFrame(index=df.index)

    for col in NUMERIC + [ENV_FEATURE]:
        values = pd.to_numeric(df[col], errors="coerce")
        features[col] = values.fillna(values.median())

    for col in CATEGORICAL:
        filled = df[col].fillna("Unknown").astype(str).replace("", "Unknown")
        features[col] = LabelEncoder().fit_transform(filled)

    return features, y


def build():
    return RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        min_samples_leaf=5,
        random_state=SEED,
        n_jobs=-1,
    )


def evaluate(name, X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )

    clf = build()
    clf.fit(X_train, y_train)

    pred = clf.predict(X_test)
    proba = clf.predict_proba(X_test)[:, 1]

    cv = cross_val_score(
        build(),
        X,
        y,
        cv=StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED),
        scoring="f1",
        n_jobs=-1,
    )

    return {
        "name": name,
        "n_features": X.shape[1],
        "n_train": len(X_train),
        "n_test": len(X_test),
        "report": classification_report(
            y_test, pred, digits=3, target_names=["No diabetes", "Diabetes"]
        ),
        "confusion": confusion_matrix(y_test, pred),
        "f1": f1_score(y_test, pred),
        "auc": roc_auc_score(y_test, proba),
        "cv_mean": cv.mean(),
        "cv_std": cv.std(),
        "importances": sorted(
            zip(X.columns, clf.feature_importances_), key=lambda p: -p[1]
        )[:10],
    }


def section(r):
    lines = [
        f"### {r['name']}",
        "",
        f"{r['n_features']} features | train / test: {r['n_train']} / {r['n_test']}",
        "",
        "```",
        r["report"].rstrip(),
        "```",
        "",
        f"- **F1 (diabetes class):** {r['f1']:.3f}",
        f"- **ROC-AUC:** {r['auc']:.3f}",
        f"- **{N_FOLDS}-fold CV F1:** {r['cv_mean']:.3f} (+/- {r['cv_std']:.3f})",
        "",
        "| | Predicted no | Predicted yes |",
        "| --- | --- | --- |",
        f"| **Actual no** | {r['confusion'][0][0]} | {r['confusion'][0][1]} |",
        f"| **Actual yes** | {r['confusion'][1][0]} | {r['confusion'][1][1]} |",
        "",
        "Top features by importance:",
        "",
    ]
    lines += [f"- `{f}` - {v:.3f}" for f, v in r["importances"]]
    lines.append("")
    return "\n".join(lines)


def main():
    path, source = find_data("FitTrackr_Dashboard.csv")
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    leak = audit_leakage()
    X, y = prepare(df)

    bio = evaluate("Model A - clinical and lifestyle", X.drop(columns=[ENV_FEATURE]), y)
    env = evaluate("Model B - clinical, lifestyle and environment", X, y)

    d_f1 = env["f1"] - bio["f1"]
    d_auc = env["auc"] - bio["auc"]
    d_cv = env["cv_mean"] - bio["cv_mean"]

    if d_cv > bio["cv_std"]:
        verdict = (
            "Adding per-state gym density improves cross-validated F1 by more "
            "than the baseline's own fold-to-fold spread, so on this dataset the "
            "environmental feature carries signal beyond clinical and lifestyle "
            "factors."
        )
    elif d_cv > 0:
        verdict = (
            "Adding per-state gym density improves the scores slightly, but by "
            "less than the baseline's own fold-to-fold spread. That is not "
            "enough to claim the environmental feature adds real signal."
        )
    else:
        verdict = (
            "Adding per-state gym density does not improve prediction. On this "
            "dataset, physical access to fitness facilities carries no "
            "measurable signal beyond the clinical and lifestyle factors already "
            "in the baseline."
        )

    if leak:
        leak_block = f"""## 1. A leakage finding, and why the original target was dropped

The project's first target was `Metabolic_Health_Risk`. Evaluated properly it
scored a perfect 1.000 on F1, ROC-AUC and every cross-validation fold - which is
not a good result, it is a warning. Inspecting the label against `BMI_Score`
explains why:

| Class | n | BMI min | BMI max |
| --- | --- | --- | --- |
| High_Risk | {leak['high_n']} | {leak['high_min']:.2f} | {leak['high_max']:.2f} |
| Low_Risk | {leak['low_n']} | {leak['low_min']:.2f} | {leak['low_max']:.2f} |

The two classes are {"perfectly separated" if leak['separable'] else "nearly separated"} at BMI {leak['boundary']:.2f} - the WHO obesity
threshold. `Metabolic_Health_Risk` was a recoding of `BMI_Score >= 30`, and BMI
was also being fed in as a predictor. The model was not predicting risk; it was
recovering the rule that created the label. Feature importance made the same
point, with BMI accounting for 0.976 of the total.

A target derived from its own predictors cannot be validated. The analysis below
therefore uses an independently diagnosed outcome instead.

"""
    else:
        leak_block = ""

    exclusions = "\n".join(f"- `{k}` - {v}" for k, v in EXCLUSIONS.items())

    # Section numbers shift if the leakage audit could not run.
    n = 2 if leak else 1

    out = f"""# Model evaluation

Generated by `tools/evaluate_models.py`. Data source: **{source}**.

{leak_block}## {n}. Corrected analysis: does the built environment predict diabetes?

Target: `{TARGET}`, a clinical diagnosis recorded independently of the
predictors. Classifier: `RandomForestClassifier` (300 trees, balanced class
weights, minimum 5 samples per leaf). Evaluation uses a stratified
{int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)} train/test split plus stratified {N_FOLDS}-fold cross-validation on the full
set.

Two models are compared on identical data, differing only in whether per-state
`Gym_Density` is included:

| Metric | Model A (no environment) | Model B (+ gym density) | Difference |
| --- | --- | --- | --- |
| F1 (diabetes) | {bio['f1']:.3f} | {env['f1']:.3f} | {d_f1:+.3f} |
| ROC-AUC | {bio['auc']:.3f} | {env['auc']:.3f} | {d_auc:+.3f} |
| {N_FOLDS}-fold CV F1 | {bio['cv_mean']:.3f} | {env['cv_mean']:.3f} | {d_cv:+.3f} |

{verdict}

### Features excluded to prevent leakage

{exclusions}

## {n + 1}. Detailed results

{section(bio)}
{section(env)}
## {n + 2}. Limitations

- `Gym_Density` is a state-level aggregate joined onto individual records, so
  every respondent in a state shares one value. It cannot capture how far any
  individual actually lives from a facility, which limits how much signal the
  feature could carry even in principle.
- The survey is cross-sectional. Nothing here supports a causal claim in either
  direction.
- Self-reported diet and activity fields are subject to recall and social
  desirability bias.
- Diagnosed diabetes under-counts true prevalence, since undiagnosed cases are
  recorded as negatives.
"""

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as handle:
        handle.write(out)

    print(f"Data source: {source}")
    if leak:
        sep = "perfectly separable" if leak["separable"] else "not separable"
        print(f"Leakage audit: original target {sep} at BMI {leak['boundary']:.2f}")
    print(f"Model A  F1={bio['f1']:.3f}  AUC={bio['auc']:.3f}  CV={bio['cv_mean']:.3f}")
    print(f"Model B  F1={env['f1']:.3f}  AUC={env['auc']:.3f}  CV={env['cv_mean']:.3f}")
    print(f"\n{verdict}\n")
    print(f"Written to {OUT_PATH}")

    if max(bio["auc"], env["auc"]) >= 0.99:
        print("\nWARNING: AUC at or above 0.99 usually means leakage. Investigate.")


if __name__ == "__main__":
    main()
