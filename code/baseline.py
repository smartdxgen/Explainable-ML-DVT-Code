#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Leakage-safe DVT classification with seven machine-learning algorithms:
Logistic Regression, ANN, SVM, AdaBoost, XGBoost, Random Forest, and CatBoost.

Expected input:
    DVT_Barzanouni.xlsx

Main outputs:
    Table_CrossValidation_7Models.xlsx
    Table_Model_Performance_7Models.xlsx
    Table_Test_Predictions_7Models.xlsx
    Table_Hyperparameters_7Models.xlsx
    Table_Schema_Audit.xlsx
    Table_MixedType_Association_Matrix.xlsx
    association_matrix_top15.png
    roc_all_7models.png
    pr_all_7models.png
    calibration_all_7models.png
    confusion_matrices_7models.png
    model_comparison_7models.png
    Table_PermutationImportance_<model>.xlsx
    Table_SHAP_Importance_<best_CV_model>.xlsx
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import re
import subprocess
import sys
import warnings
from pathlib import Path


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import chi2_contingency
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OrdinalEncoder
from sklearn.svm import SVC
from xgboost import XGBClassifier


RANDOM_STATE = 42
TARGET = "DVT_Outcome"
ID_CANDIDATES = ("Patient_ID", "patient_id", "ID", "Id")
CONTINUOUS_FEATURES = [
    "Age",
    "BMI",
    "Days_After_Recent_Surgery",
    "BP_Sys",
    "BP_Dia",
    "RR",
    "Pulse",
    "Temperature",
    "BS",
    "RBC",
    "WBC",
    "HB",
    "HCT",
    "PLT",
    "INR",
    "PT_Sec",
    "PTT_Sec",
    "MCHC",
    "MCH",
    "MCV",
    "RDW",
    "Creatinine",
    "K",
    "Na",
    "Urea",
    "ESR",
    "CRP",
    "Bilirubin_Total",
]
CATEGORICAL_FEATURES = [
    "Gender",
    "Place_of_Residence",
    "History_of_DVT",
    "Pregnancy",
    "DLP",
    "DM",
    "HTN",
    "HF",
    "IHD",
    "Disk_Disease",
    "PTE",
    "COPD",
    "CKD",
    "Cancer",
    "Anemia",
    "Prostate",
    "Autoimmune",
    "Heart_Surgery",
    "Trauma",
    "Liver_Disease",
    "Stroke_CVA",
    "Neurologic",
    "Bedridden",
    "Coag_Disorder",
    "Thyroid",
    "OCP",
    "Anticoagulant_Use",
    "Surgery_Lower_Limb",
    "Recent_Surgery",
    "Leg_Right",
    "Leg_Left",
    "Leg_Pain",
    "Leg_Tenderness",
    "Leg_Swelling",
    "Leg_Redness",
    "Leg_Warmth",
    "Leg_Size_Diff",
    "Limb_Heaviness_Tightness",
    "Blood_A+",
    "Blood_A-",
    "Blood_B+",
    "Blood_B-",
    "Blood_AB+",
    "Blood_AB-",
    "Blood_O+",
    "Blood_O-",
    "Blood_Unknown",
    "Alcohol_Use",
    "Hookah_Use",
    "Smoking",
    "Drug_Use",
]
INVALID_MARKERS = [
    "#DIV/0!",
    "#DIV/0",
    "null",
    "NULL",
    "None",
    "nan",
    "NaN",
    "*",
    "",
]
PALETTE = [
    "#20808D",
    "#A84B2F",
    "#7A39BB",
    "#D19900",
    "#1B474D",
    "#944454",
    "#437A22",
]


def banner(title: str) -> None:
    print("\n" + "=" * 92)
    print(title)
    print("=" * 92)


def try_convert_num(value):
    """Convert numeric strings such as 3/9 to 3.9; preserve nonnumeric values."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (pd.Timestamp, datetime.datetime, datetime.date)):
        return value
    text = str(value).strip()
    if re.fullmatch(r"[-+]?\d+/\d+(?:\.\d+)?", text):
        return float(text.replace("/", "."))
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text):
        return float(text)
    return value


def load_and_clean(path: Path) -> pd.DataFrame:
    banner("STEP 1: Load and clean data")
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Place DVT_Barzanouni.xlsx beside this script "
            "or pass its path with --data."
        )
    df = pd.read_excel(path)
    df.columns = df.columns.astype(str).str.strip()
    print(f"Raw data: {df.shape[0]} rows × {df.shape[1]} columns")

    n_invalid = int(df.isin(INVALID_MARKERS).sum().sum())
    df = df.replace(INVALID_MARKERS, np.nan)
    print(f"Invalid markers converted to NaN: {n_invalid}")

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].map(try_convert_num)

    if TARGET not in df.columns:
        raise KeyError(f"Required target column '{TARGET}' was not found.")
    before = len(df)
    df = df.loc[df[TARGET].notna()].reset_index(drop=True)
    print(f"Rows removed because target was missing: {before - len(df)}")
    return df


def normalize_binary_target(series: pd.Series) -> pd.Series:
    """Return a validated 0/1 target while supporting common text labels."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all() and set(numeric.astype(int).unique()) <= {0, 1}:
        return numeric.astype(int)

    mapping = {
        "0": 0,
        "no": 0,
        "no dvt": 0,
        "negative": 0,
        "منفی": 0,
        "بدون dvt": 0,
        "1": 1,
        "yes": 1,
        "dvt": 1,
        "positive": 1,
        "مثبت": 1,
        "دارای dvt": 1,
    }
    encoded = series.astype(str).str.strip().str.lower().map(mapping)
    if encoded.isna().any():
        unknown = sorted(series.loc[encoded.isna()].astype(str).unique())
        raise ValueError(f"Unrecognized target values: {unknown}")
    return encoded.astype(int)


def prepare_features_with_explicit_schema(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], list[str], pd.DataFrame]:
    """
    Select and type predictors using the prespecified 83-column study schema.

    Explicit typing prevents sparse continuous laboratory variables (for example
    HB) from being incorrectly inferred as categorical. Unexpected columns are
    excluded to keep the analysis reproducible. Missing expected predictors are
    reported and the analysis continues with the expected columns that exist.
    """
    if df.columns.duplicated().any():
        duplicates = sorted(df.columns[df.columns.duplicated()].unique())
        raise ValueError(f"Duplicate column names were found: {duplicates}")

    expected_features = CONTINUOUS_FEATURES + CATEGORICAL_FEATURES
    continuous_cols = [col for col in CONTINUOUS_FEATURES if col in df.columns]
    categorical_cols = [col for col in CATEGORICAL_FEATURES if col in df.columns]
    missing_expected = [col for col in expected_features if col not in df.columns]
    known_columns = set(expected_features) | {TARGET} | set(ID_CANDIDATES)
    unexpected = [col for col in df.columns if col not in known_columns]

    if missing_expected:
        print(f"WARNING - Expected predictors not found: {missing_expected}")
    if unexpected:
        print(f"WARNING - Unexpected columns excluded from modeling: {unexpected}")
    if not continuous_cols and not categorical_cols:
        raise ValueError("None of the prespecified predictor columns were found.")

    x = df[continuous_cols + categorical_cols].copy()
    audit_rows = []
    for col in continuous_cols:
        original = x[col].copy()
        converted = original.map(try_convert_num)
        datetime_mask = converted.map(
            lambda value: isinstance(
                value, (pd.Timestamp, datetime.datetime, datetime.date)
            )
        )
        converted.loc[datetime_mask] = np.nan
        x[col] = pd.to_numeric(converted, errors="coerce")
        newly_missing = int((original.notna() & x[col].isna()).sum())
        audit_rows.append(
            {
                "Feature": col,
                "ExpectedType": "continuous",
                "Present": True,
                "NonMissingBefore": int(original.notna().sum()),
                "ValuesCoercedToMissing": newly_missing,
            }
        )
        if newly_missing:
            print(
                f"WARNING - {col}: {newly_missing} nonnumeric value(s) "
                "converted to NaN."
            )

    for col in categorical_cols:
        audit_rows.append(
            {
                "Feature": col,
                "ExpectedType": "categorical",
                "Present": True,
                "NonMissingBefore": int(x[col].notna().sum()),
                "ValuesCoercedToMissing": 0,
            }
        )

    for col in missing_expected:
        audit_rows.append(
            {
                "Feature": col,
                "ExpectedType": (
                    "continuous" if col in CONTINUOUS_FEATURES else "categorical"
                ),
                "Present": False,
                "NonMissingBefore": 0,
                "ValuesCoercedToMissing": 0,
            }
        )

    return x, continuous_cols, categorical_cols, pd.DataFrame(audit_rows)


def categorical_values_to_strings(values):
    """
    Make categorical values type-consistent for OrdinalEncoder.

    Excel columns can contain mixed Python types (for example datetime objects,
    numbers, and strings in the same column). OrdinalEncoder requires every
    nonmissing value in a column to have one uniform type. This transformer
    converts nonmissing categorical values to strings while preserving missing
    values as np.nan. It is fitted/executed inside each training fold.
    """
    def normalize_value(value):
        if pd.isna(value):
            return np.nan
        if isinstance(value, (bool, np.bool_)):
            return str(int(value))
        if isinstance(value, (int, float, np.integer, np.floating)):
            numeric = float(value)
            if np.isfinite(numeric) and numeric.is_integer():
                return str(int(numeric))
        return str(value).strip()

    if isinstance(values, pd.DataFrame):
        result = values.astype(object).copy()
        for col in result.columns:
            result[col] = result[col].map(normalize_value)
        return result

    array = np.asarray(values, dtype=object).copy()
    for index, value in np.ndenumerate(array):
        array[index] = normalize_value(value)
    return array


def make_preprocessor(
    continuous_cols: list[str], categorical_cols: list[str]
) -> ColumnTransformer:
    """
    Fit all preprocessing only on each training fold.

    Continuous variables: KNN imputation then Min-Max scaling.
    Categorical variables: most-frequent imputation then ordinal encoding.
    """
    transformers = []
    if continuous_cols:
        continuous_pipe = Pipeline(
            steps=[
                ("imputer", KNNImputer(n_neighbors=5, weights="distance")),
                ("scaler", MinMaxScaler()),
            ]
        )
        transformers.append(("continuous", continuous_pipe, continuous_cols))

    if categorical_cols:
        categorical_pipe = Pipeline(
            steps=[
                (
                    "type_normalizer",
                    FunctionTransformer(
                        categorical_values_to_strings,
                        validate=False,
                        feature_names_out="one-to-one",
                    ),
                ),
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
            ]
        )
        transformers.append(("categorical", categorical_pipe, categorical_cols))

    if not transformers:
        raise ValueError("No usable predictor columns were found.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def corrected_cramers_v(first: pd.Series, second: pd.Series) -> float:
    """Bias-corrected Cramér's V for two categorical variables."""
    pair = pd.DataFrame({"first": first, "second": second}).dropna()
    if pair.empty:
        return np.nan
    table = pd.crosstab(pair["first"], pair["second"])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0

    n = table.to_numpy().sum()
    if n <= 1:
        return np.nan
    chi2 = chi2_contingency(table, correction=False)[0]
    phi2 = chi2 / n
    rows, cols = table.shape
    phi2_corrected = max(
        0.0, phi2 - ((cols - 1) * (rows - 1)) / (n - 1)
    )
    rows_corrected = rows - ((rows - 1) ** 2) / (n - 1)
    cols_corrected = cols - ((cols - 1) ** 2) / (n - 1)
    denominator = min(rows_corrected - 1, cols_corrected - 1)
    if denominator <= 0:
        return 0.0
    return float(np.sqrt(phi2_corrected / denominator))


def correlation_ratio(categories: pd.Series, values: pd.Series) -> float:
    """Eta correlation ratio for one categorical and one continuous variable."""
    pair = pd.DataFrame({"category": categories, "value": values}).dropna()
    if pair.empty:
        return np.nan
    numeric = pd.to_numeric(pair["value"], errors="coerce")
    valid = numeric.notna()
    pair = pair.loc[valid].copy()
    pair["value"] = numeric.loc[valid].to_numpy()
    if pair.empty or pair["category"].nunique() < 2:
        return 0.0

    grand_mean = pair["value"].mean()
    total_sum_squares = float(
        np.square(pair["value"] - grand_mean).sum()
    )
    if total_sum_squares <= 0:
        return 0.0
    between_sum_squares = 0.0
    for _, group in pair.groupby("category", observed=True):
        between_sum_squares += len(group) * (
            float(group["value"].mean()) - grand_mean
        ) ** 2
    return float(np.sqrt(max(0.0, between_sum_squares / total_sum_squares)))


def save_mixed_type_association_analysis(
    x: pd.DataFrame,
    continuous_cols: list[str],
    categorical_cols: list[str],
    output_dir: Path,
    top_n: int = 15,
) -> None:
    """
    Save a full mixed-type association matrix and a readable reduced heatmap.

    Measures are absolute Pearson r for two continuous variables, corrected
    Cramér's V for two categorical variables, and Eta for mixed pairs.
    """
    banner("STEP 2: Mixed-type feature association analysis")
    columns = continuous_cols + categorical_cols
    association = pd.DataFrame(
        np.eye(len(columns)), index=columns, columns=columns, dtype=float
    )
    measure = pd.DataFrame(
        "Diagonal", index=columns, columns=columns, dtype=object
    )
    categorical_data = categorical_values_to_strings(x[categorical_cols])

    for left_index, left in enumerate(columns):
        for right_index in range(left_index + 1, len(columns)):
            right = columns[right_index]
            if left in continuous_cols and right in continuous_cols:
                pair = x[[left, right]].dropna()
                value = (
                    abs(float(pair[left].corr(pair[right])))
                    if len(pair) >= 2
                    else np.nan
                )
                method = "|Pearson r|"
            elif left in categorical_cols and right in categorical_cols:
                value = corrected_cramers_v(
                    categorical_data[left], categorical_data[right]
                )
                method = "Corrected Cramer's V"
            else:
                categorical_name = (
                    left if left in categorical_cols else right
                )
                continuous_name = (
                    left if left in continuous_cols else right
                )
                value = correlation_ratio(
                    categorical_data[categorical_name],
                    x[continuous_name],
                )
                method = "Eta"

            association.loc[left, right] = value
            association.loc[right, left] = value
            measure.loc[left, right] = method
            measure.loc[right, left] = method

    diagonal = pd.DataFrame(
        np.eye(len(columns), dtype=bool),
        index=columns,
        columns=columns,
    )
    without_diagonal = association.mask(diagonal)
    ranking = (
        without_diagonal.mean(axis=1, skipna=True)
        .sort_values(ascending=False)
        .rename_axis("Feature")
        .reset_index(name="MeanAssociationWithOtherFeatures")
    )
    pair_rows = []
    for left_index, left in enumerate(columns):
        for right in columns[left_index + 1 :]:
            pair_rows.append(
                {
                    "Feature1": left,
                    "Feature2": right,
                    "AssociationStrength": association.loc[left, right],
                    "Measure": measure.loc[left, right],
                }
            )
    strongest_pairs = pd.DataFrame(pair_rows).sort_values(
        "AssociationStrength", ascending=False, na_position="last"
    )

    with pd.ExcelWriter(
        output_dir / "Table_MixedType_Association_Matrix.xlsx"
    ) as writer:
        association.to_excel(writer, sheet_name="AssociationStrength")
        measure.to_excel(writer, sheet_name="MeasureUsed")
        ranking.to_excel(writer, sheet_name="FeatureRanking", index=False)
        strongest_pairs.to_excel(writer, sheet_name="StrongestPairs", index=False)

    selected = ranking.head(min(top_n, len(ranking)))["Feature"].tolist()
    reduced = association.loc[selected, selected]
    mask = np.triu(np.ones_like(reduced, dtype=bool), k=0)
    figure_size = max(11, 0.58 * len(selected))
    fig, ax = plt.subplots(
        figsize=(figure_size, figure_size * 0.88), layout="constrained"
    )
    sns.heatmap(
        reduced,
        mask=mask,
        cmap="mako",
        vmin=0,
        vmax=1,
        square=True,
        annot=False,
        linewidths=0.35,
        linecolor="#F7F6F2",
        cbar_kws={"label": "Association strength (0–1)", "shrink": 0.72},
        ax=ax,
    )
    ax.set_title(
        f"Mixed-type association matrix: top {len(selected)} features\n"
        "|Pearson r|, corrected Cramér's V, and Eta",
        pad=14,
    )
    ax.tick_params(axis="x", labelrotation=55, labelsize=8)
    ax.tick_params(axis="y", labelrotation=0, labelsize=8)
    fig.savefig(
        output_dir / "association_matrix_top15.png",
        dpi=220,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    print(
        "Full training-set feature matrix saved to Excel; the figure is limited "
        f"to the top {len(selected)} features for readability."
    )


def get_models() -> dict[str, object]:
    """Seven prespecified models; no Grid Search is performed."""
    return {
        "LogisticRegression": LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
        "ANN": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.0001,
            learning_rate_init=0.001,
            max_iter=2000,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=30,
            random_state=RANDOM_STATE,
        ),
        "SVM": CalibratedClassifierCV(
            estimator=SVC(
                C=1.0,
                kernel="rbf",
                gamma="scale",
            ),
            method="sigmoid",
            cv=3,
            ensemble=False,
        ),
        "AdaBoost": AdaBoostClassifier(
            n_estimators=200,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=300,
            depth=6,
            learning_rate=0.05,
            loss_function="Logloss",
            eval_metric="AUC",
            verbose=0,
            random_state=RANDOM_STATE,
            thread_count=1,
            allow_writing_files=False,
        ),
    }


def specificity_score(y_true, y_pred) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return tn / (tn + fp) if (tn + fp) else np.nan


def bootstrap_auc_ci(
    y_true: pd.Series,
    probabilities: np.ndarray,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = RANDOM_STATE,
) -> tuple[float, float]:
    """Stratified bootstrap confidence interval for test-set AUC."""
    y_array = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    positive_idx = np.flatnonzero(y_array == 1)
    negative_idx = np.flatnonzero(y_array == 0)
    rng = np.random.default_rng(seed)
    auc_values = np.empty(n_bootstrap, dtype=float)

    for i in range(n_bootstrap):
        sample_idx = np.concatenate(
            [
                rng.choice(positive_idx, len(positive_idx), replace=True),
                rng.choice(negative_idx, len(negative_idx), replace=True),
            ]
        )
        auc_values[i] = roc_auc_score(
            y_array[sample_idx], probabilities[sample_idx]
        )

    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(auc_values, [alpha, 1.0 - alpha])
    return float(low), float(high)


def build_model_pipeline(preprocessor: ColumnTransformer, model) -> ImbPipeline:
    return ImbPipeline(
        steps=[
            ("preprocess", clone(preprocessor)),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", clone(model)),
        ]
    )


def cross_validate_models(
    models: dict[str, object],
    preprocessor: ColumnTransformer,
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> pd.DataFrame:
    banner("STEP 3: Leakage-safe stratified 5-fold cross-validation")
    cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    scoring = {
        "AUC": "roc_auc",
        "Accuracy": "accuracy",
        "BalancedAccuracy": "balanced_accuracy",
        "Precision": make_scorer(precision_score, zero_division=0),
        "Recall": make_scorer(recall_score, zero_division=0),
        "Specificity": make_scorer(specificity_score),
        "F1": make_scorer(f1_score, zero_division=0),
        "PR_AUC": "average_precision",
        "MCC": make_scorer(matthews_corrcoef),
    }

    rows = []
    for name, model in models.items():
        print(f"Cross-validating {name} ...")
        pipeline = build_model_pipeline(preprocessor, model)
        scores = cross_validate(
            pipeline,
            x_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            n_jobs=1,
            error_score="raise",
        )
        row = {"Model": name}
        for metric in scoring:
            values = scores[f"test_{metric}"]
            row[f"CV_{metric}_mean"] = float(np.mean(values))
            row[f"CV_{metric}_std"] = float(np.std(values, ddof=1))
        row["CV_FitTime_mean_sec"] = float(np.mean(scores["fit_time"]))
        rows.append(row)
        print(
            f"  AUC={row['CV_AUC_mean']:.3f} ± {row['CV_AUC_std']:.3f} | "
            f"F1={row['CV_F1_mean']:.3f} | MCC={row['CV_MCC_mean']:.3f}"
        )

    return pd.DataFrame(rows).sort_values("CV_AUC_mean", ascending=False)


def evaluate_test_set(
    models: dict[str, object],
    preprocessor: ColumnTransformer,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path,
) -> tuple[pd.DataFrame, dict[str, ImbPipeline], pd.DataFrame]:
    banner("STEP 4: Final model fitting and independent test-set evaluation")
    rows = []
    prediction_table = pd.DataFrame(
        {"RowIndex": x_test.index, "TrueLabel": y_test.to_numpy()}
    )
    fitted_models: dict[str, ImbPipeline] = {}

    fig_roc, ax_roc = plt.subplots(figsize=(9, 7), layout="constrained")
    fig_pr, ax_pr = plt.subplots(figsize=(9, 7), layout="constrained")
    fig_cal, ax_cal = plt.subplots(figsize=(9, 7), layout="constrained")
    fig_cm, axes_cm = plt.subplots(2, 4, figsize=(16, 8), layout="constrained")
    axes_cm = axes_cm.ravel()

    prevalence = float(y_test.mean())
    for index, (name, model) in enumerate(models.items()):
        print(f"Fitting and evaluating {name} ...")
        pipeline = build_model_pipeline(preprocessor, model)
        pipeline.fit(x_train, y_train)
        fitted_models[name] = pipeline

        probabilities = pipeline.predict_proba(x_test)[:, 1]
        predictions = pipeline.predict(x_test).astype(int)
        prediction_table[f"{name}_Probability"] = probabilities
        prediction_table[f"{name}_Prediction"] = predictions

        auc = roc_auc_score(y_test, probabilities)
        ci_low, ci_high = bootstrap_auc_ci(y_test, probabilities)
        accuracy = accuracy_score(y_test, predictions)
        balanced_accuracy = balanced_accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)
        specificity = specificity_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, zero_division=0)
        pr_auc = average_precision_score(y_test, probabilities)
        mcc = matthews_corrcoef(y_test, predictions)
        brier = brier_score_loss(y_test, probabilities)
        tn, fp, fn, tp = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).ravel()

        rows.append(
            {
                "Model": name,
                "AUC": auc,
                "AUC_CI95_Low": ci_low,
                "AUC_CI95_High": ci_high,
                "Accuracy": accuracy,
                "BalancedAccuracy": balanced_accuracy,
                "Precision": precision,
                "Recall_Sensitivity": recall,
                "Specificity": specificity,
                "F1": f1,
                "PR_AUC_AveragePrecision": pr_auc,
                "MCC": mcc,
                "Brier": brier,
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
            }
        )

        print(
            f"  AUC={auc:.3f} (95% bootstrap CI {ci_low:.3f}–{ci_high:.3f}) | "
            f"F1={f1:.3f} | Sens={recall:.3f} | Spec={specificity:.3f} | "
            f"MCC={mcc:.3f}"
        )
        report = classification_report(
            y_test,
            predictions,
            target_names=["No DVT", "DVT"],
            zero_division=0,
        )
        (output_dir / f"classification_report_{name}.txt").write_text(
            report, encoding="utf-8"
        )

        color = PALETTE[index]
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        ax_roc.plot(fpr, tpr, lw=2, color=color, label=f"{name} ({auc:.3f})")
        pr_precision, pr_recall, _ = precision_recall_curve(
            y_test, probabilities
        )
        ax_pr.plot(
            pr_recall,
            pr_precision,
            lw=2,
            color=color,
            label=f"{name} ({pr_auc:.3f})",
        )
        prob_true, prob_pred = calibration_curve(
            y_test, probabilities, n_bins=8, strategy="quantile"
        )
        ax_cal.plot(
            prob_pred,
            prob_true,
            "o-",
            lw=1.6,
            color=color,
            label=f"{name} (Brier={brier:.3f})",
        )

        cm = confusion_matrix(y_test, predictions, labels=[0, 1])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            square=True,
            ax=axes_cm[index],
        )
        axes_cm[index].set_title(name, fontweight="bold")
        axes_cm[index].set_xlabel("Predicted")
        axes_cm[index].set_ylabel("Actual")
        axes_cm[index].set_xticklabels(["No DVT", "DVT"])
        axes_cm[index].set_yticklabels(["No DVT", "DVT"], rotation=0)

    axes_cm[-1].axis("off")
    ax_roc.plot([0, 1], [0, 1], "--", color="#7A7974", lw=1)
    ax_roc.set(
        xlabel="False-positive rate",
        ylabel="True-positive rate",
        title="ROC curves on the independent test set",
    )
    ax_roc.legend(loc="lower right", fontsize=9)

    ax_pr.axhline(prevalence, ls="--", color="#7A7974", lw=1)
    ax_pr.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Precision–recall curves on the independent test set",
    )
    ax_pr.legend(loc="lower left", fontsize=9)

    ax_cal.plot([0, 1], [0, 1], "--", color="#7A7974", lw=1)
    ax_cal.set(
        xlabel="Mean predicted probability",
        ylabel="Observed positive fraction",
        title="Calibration curves on the independent test set",
    )
    ax_cal.legend(loc="upper left", fontsize=8)

    fig_roc.savefig(
        output_dir / "roc_all_7models.png", dpi=180, bbox_inches="tight"
    )
    fig_pr.savefig(
        output_dir / "pr_all_7models.png", dpi=180, bbox_inches="tight"
    )
    fig_cal.savefig(
        output_dir / "calibration_all_7models.png",
        dpi=180,
        bbox_inches="tight",
    )
    fig_cm.savefig(
        output_dir / "confusion_matrices_7models.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig_roc)
    plt.close(fig_pr)
    plt.close(fig_cal)
    plt.close(fig_cm)

    performance = pd.DataFrame(rows).sort_values("AUC", ascending=False)
    return performance, fitted_models, prediction_table


def save_model_comparison(performance: pd.DataFrame, output_dir: Path) -> None:
    metrics = ["AUC", "PR_AUC_AveragePrecision", "F1", "MCC", "Brier"]
    long_df = performance.melt(
        id_vars="Model",
        value_vars=metrics,
        var_name="Metric",
        value_name="Value",
    )
    fig, ax = plt.subplots(figsize=(12, 7), layout="constrained")
    sns.barplot(
        data=long_df,
        x="Model",
        y="Value",
        hue="Metric",
        palette=PALETTE[: len(metrics)],
        ax=ax,
    )
    ax.set_title("Independent test-set performance across seven models")
    ax.set_xlabel("")
    ax.set_ylabel("Metric value")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=25)
    ax.legend(title="")
    fig.savefig(
        output_dir / "model_comparison_7models.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_permutation_importance(
    performance: pd.DataFrame,
    fitted_models: dict[str, ImbPipeline],
    x_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path,
    top_n_models: int = 3,
) -> None:
    banner("STEP 5: Permutation importance for the top models")
    for name in performance.head(top_n_models)["Model"]:
        print(f"Permutation importance: {name}")
        result = permutation_importance(
            fitted_models[name],
            x_test,
            y_test,
            scoring="roc_auc",
            n_repeats=20,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        table = pd.DataFrame(
            {
                "Feature": x_test.columns,
                "ImportanceMean": result.importances_mean,
                "ImportanceSD": result.importances_std,
            }
        ).sort_values("ImportanceMean", ascending=False)
        table.to_excel(
            output_dir / f"Table_PermutationImportance_{name}.xlsx",
            index=False,
        )

        plot_table = table.head(15).sort_values("ImportanceMean")
        fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
        ax.barh(
            plot_table["Feature"],
            plot_table["ImportanceMean"],
            xerr=plot_table["ImportanceSD"],
            color="#20808D",
            alpha=0.9,
        )
        ax.set_title(f"Permutation importance by test AUC: {name}")
        ax.set_xlabel("Mean decrease in AUC")
        fig.savefig(
            output_dir / f"permutation_importance_{name}.png",
            dpi=180,
            bbox_inches="tight",
        )
        plt.close(fig)


def save_native_importance(
    fitted_models: dict[str, ImbPipeline], output_dir: Path
) -> None:
    for name in ["AdaBoost", "XGBoost", "RandomForest", "CatBoost"]:
        pipeline = fitted_models[name]
        classifier = pipeline.named_steps["clf"]
        if not hasattr(classifier, "feature_importances_"):
            continue
        feature_names = pipeline.named_steps[
            "preprocess"
        ].get_feature_names_out()
        table = pd.DataFrame(
            {
                "Feature": feature_names,
                "Importance": classifier.feature_importances_,
            }
        ).sort_values("Importance", ascending=False)
        table.to_excel(
            output_dir / f"Table_FeatureImportance_{name}.xlsx", index=False
        )


def save_best_model_shap(
    cv_results: pd.DataFrame,
    fitted_models: dict[str, ImbPipeline],
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path,
) -> None:
    """Run model-appropriate SHAP analysis for the best model by mean CV AUC."""
    best_name = str(cv_results.iloc[0]["Model"])
    best_cv_auc = float(cv_results.iloc[0]["CV_AUC_mean"])
    banner(
        f"STEP 6: SHAP analysis for best CV model "
        f"({best_name}, mean AUC={best_cv_auc:.3f})"
    )
    pipeline = fitted_models[best_name]
    preprocessor = pipeline.named_steps["preprocess"]
    classifier = pipeline.named_steps["clf"]
    transformed_train = preprocessor.transform(x_train)
    transformed_test = preprocessor.transform(x_test)
    feature_names = preprocessor.get_feature_names_out()
    transformed_train_df = pd.DataFrame(
        transformed_train,
        columns=feature_names,
        index=x_train.index,
    )
    transformed_df = pd.DataFrame(
        transformed_test,
        columns=feature_names,
        index=x_test.index,
    )
    global_df = shap.sample(
        transformed_train_df,
        min(100, len(transformed_train_df)),
        random_state=RANDOM_STATE,
    )

    tree_models = {"XGBoost", "RandomForest", "CatBoost"}
    if best_name in tree_models:
        explainer = shap.TreeExplainer(classifier)
        global_explanation = explainer(global_df)
        test_explanation = explainer(transformed_df)
        explainer_type = "TreeExplainer"
        output_scale = (
            "raw margin / log-odds"
            if best_name in {"XGBoost", "CatBoost"}
            else "model output"
        )
    elif best_name == "LogisticRegression":
        background = shap.sample(
            transformed_train_df,
            min(100, len(transformed_train_df)),
            random_state=RANDOM_STATE,
        )
        explainer = shap.LinearExplainer(classifier, background)
        global_explanation = explainer(global_df)
        test_explanation = explainer(transformed_df)
        explainer_type = "LinearExplainer"
        output_scale = "log-odds"
    else:
        background = shap.sample(
            transformed_train_df,
            min(25, len(transformed_train_df)),
            random_state=RANDOM_STATE,
        )

        def predict_positive_probability(values):
            return classifier.predict_proba(values)[:, 1]

        explainer = shap.Explainer(
            predict_positive_probability,
            background.to_numpy(),
            algorithm="permutation",
            feature_names=list(feature_names),
        )
        global_explanation = explainer(
            global_df.to_numpy(),
            max_evals=max(2 * len(feature_names) + 1, 200),
        )
        test_explanation = explainer(
            transformed_df.to_numpy(),
            max_evals=max(2 * len(feature_names) + 1, 200),
        )
        explainer_type = "PermutationExplainer"
        output_scale = "predicted probability"

    def select_positive_class(explanation):
        if np.asarray(explanation.values).ndim == 3:
            if explanation.values.shape[-1] == 2:
                return explanation[:, :, 1]
            raise ValueError(
                "Unexpected multi-output SHAP shape: "
                f"{explanation.values.shape}"
            )
        return explanation

    global_explanation = select_positive_class(global_explanation)
    test_explanation = select_positive_class(test_explanation)
    shap_values = np.asarray(global_explanation.values)
    if shap_values.ndim != 2:
        raise ValueError(f"Unexpected SHAP shape: {shap_values.shape}")
    print(
        f"SHAP model selected by CV AUC: {best_name}; "
        f"explainer: {explainer_type}"
    )

    importance = pd.DataFrame(
        {
            "Feature": feature_names,
            "MeanAbsoluteSHAP": np.abs(shap_values).mean(axis=0),
            "Model": best_name,
            "CV_AUC_mean": best_cv_auc,
            "Explainer": explainer_type,
            "SHAP_OutputScale": output_scale,
            "GlobalExplanationData": "Training set sample",
        }
    ).sort_values("MeanAbsoluteSHAP", ascending=False)
    importance.to_excel(
        output_dir / f"Table_SHAP_Importance_{best_name}.xlsx", index=False
    )

    shap.summary_plot(
        shap_values,
        global_df,
        plot_type="bar",
        max_display=20,
        show=False,
    )
    plt.title(
        f"{best_name} SHAP importance on training data\n"
        f"Best model by CV AUC; scale: {output_scale}"
    )
    plt.tight_layout()
    plt.savefig(
        output_dir / f"shap_summary_bar_{best_name}.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()

    shap.summary_plot(
        shap_values,
        global_df,
        max_display=20,
        show=False,
    )
    plt.title(
        f"{best_name} SHAP distribution on training data\n"
        f"Direction and magnitude; scale: {output_scale}"
    )
    plt.tight_layout()
    plt.savefig(
        output_dir / f"shap_summary_beeswarm_{best_name}.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()

    probabilities = pipeline.predict_proba(x_test)[:, 1]
    ordered = np.argsort(probabilities)
    selected = {
        "highest_risk": ordered[-1],
        "median_risk": ordered[len(ordered) // 2],
        "lowest_risk": ordered[0],
    }

    for label, position in selected.items():
        local_explanation = test_explanation[position]
        shap.plots.waterfall(local_explanation, max_display=15, show=False)
        plt.title(
            f"{best_name} SHAP waterfall ({output_scale}): {label}\n"
            f"Predicted p={probabilities[position]:.3f}, "
            f"true={int(y_test.iloc[position])}"
        )
        plt.tight_layout()
        plt.savefig(
            output_dir / f"shap_waterfall_{best_name}_{label}.png",
            dpi=180,
            bbox_inches="tight",
        )
        plt.close()


def save_hyperparameters(
    models: dict[str, object], output_dir: Path
) -> None:
    rows = []
    for name, model in models.items():
        params = model.get_params(deep=False)
        rows.append(
            {
                "Model": name,
                "Hyperparameters_JSON": json.dumps(
                    params, ensure_ascii=False, default=str, sort_keys=True
                ),
            }
        )
    pd.DataFrame(rows).to_excel(
        output_dir / "Table_Hyperparameters_7Models.xlsx", index=False
    )


def main() -> None:
    # Resolve input/output relative to this file, not the PowerShell directory.
    # This makes the VS Code "Run Python File" button work from any location.
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Evaluate seven machine-learning models for DVT."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=script_dir.parent / "data" / "DVT_Barzanouni.xlsx",
        help="Path to the input Excel dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=script_dir.parent / "outputs" / "baseline",
        help="Directory for generated tables, figures, and reports.",
    )
    args = parser.parse_args()
    args.data = args.data.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    args.output.mkdir(parents=True, exist_ok=True)

    warnings.filterwarnings(
        "ignore",
        message=".*The least populated class in y has only.*",
    )
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "font.size": 10,
        }
    )

    df = load_and_clean(args.data)
    y = normalize_binary_target(df[TARGET])
    x, continuous_cols, categorical_cols, schema_audit = (
        prepare_features_with_explicit_schema(df)
    )
    schema_audit.to_excel(args.output / "Table_Schema_Audit.xlsx", index=False)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    empty_cols = [col for col in x_train.columns if x_train[col].notna().sum() == 0]
    if empty_cols:
        print(f"Dropped all-missing training columns: {empty_cols}")
        x_train = x_train.drop(columns=empty_cols)
        x_test = x_test.drop(columns=empty_cols)
        continuous_cols = [col for col in continuous_cols if col not in empty_cols]
        categorical_cols = [col for col in categorical_cols if col not in empty_cols]

    save_mixed_type_association_analysis(
        x_train,
        continuous_cols,
        categorical_cols,
        args.output,
        top_n=15,
    )

    print(f"Train: {len(x_train)} | Test: {len(x_test)}")
    print(f"Train class counts: {y_train.value_counts().to_dict()}")
    print(f"Continuous predictors ({len(continuous_cols)}): {continuous_cols}")
    print(f"Categorical predictors ({len(categorical_cols)}): {categorical_cols}")

    missing_before = pd.DataFrame(
        {
            "Feature": x_train.columns,
            "Train_Missing_N": x_train.isna().sum().to_numpy(),
            "Train_Missing_Percent": (
                x_train.isna().mean().mul(100).to_numpy()
            ),
            "Test_Missing_N": x_test.isna().sum().to_numpy(),
            "Test_Missing_Percent": (
                x_test.isna().mean().mul(100).to_numpy()
            ),
        }
    )
    missing_before.to_excel(
        args.output / "Table_Missing_Before_Imputation.xlsx", index=False
    )

    preprocessor = make_preprocessor(continuous_cols, categorical_cols)
    models = get_models()
    cv_results = cross_validate_models(
        models, preprocessor, x_train, y_train
    )
    performance, fitted_models, predictions = evaluate_test_set(
        models,
        preprocessor,
        x_train,
        y_train,
        x_test,
        y_test,
        args.output,
    )

    cv_results.to_excel(
        args.output / "Table_CrossValidation_7Models.xlsx", index=False
    )
    performance.to_excel(
        args.output / "Table_Model_Performance_7Models.xlsx", index=False
    )
    predictions.to_excel(
        args.output / "Table_Test_Predictions_7Models.xlsx", index=False
    )
    save_hyperparameters(models, args.output)
    save_model_comparison(performance, args.output)
    save_permutation_importance(
        performance, fitted_models, x_test, y_test, args.output
    )
    save_native_importance(fitted_models, args.output)
    save_best_model_shap(
        cv_results,
        fitted_models,
        x_train,
        x_test,
        y_test,
        args.output,
    )

    banner("FINAL RESULTS")
    print("\nCross-validation ranking:")
    print(
        cv_results[
            ["Model", "CV_AUC_mean", "CV_AUC_std", "CV_F1_mean", "CV_MCC_mean"]
        ].round(3).to_string(index=False)
    )
    print("\nIndependent test-set ranking:")
    print(
        performance[
            [
                "Model",
                "AUC",
                "AUC_CI95_Low",
                "AUC_CI95_High",
                "F1",
                "MCC",
                "Brier",
            ]
        ].round(3).to_string(index=False)
    )
    print(f"\nAll outputs saved in: {args.output.resolve()}")


if __name__ == "__main__":
    main()
