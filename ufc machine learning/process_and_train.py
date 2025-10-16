import os
import re
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
import joblib

FEATURES: List[str] = [
    "sig_str_diff",
    "td_diff",
    "kd_diff",
    "ctrl_diff",
    "reach_diff_in",
    "height_diff_in",
    "weight_diff_lb",
    "sig_acc_diff",
]


def _is_missing_token(value: str) -> bool:
    return value in {"", "--", "n/a", "na", "nan", "none"}


def parse_height_to_in(height_str: str) -> float:
    """
    Convert a height string (e.g., "5' 10\"", "6-2") to total inches.
    Returns NaN when parsing fails.
    """
    if not isinstance(height_str, str):
        return np.nan
    raw = height_str.strip()
    if not raw:
        return np.nan
    normalized = raw.lower().replace(" ", "")
    normalized = normalized.replace("′", "'").replace("″", '"')
    if _is_missing_token(normalized):
        return np.nan
    pattern = re.compile(
        r"^\s*(?P<feet>\d+)(?:\s*(?:'|ft|feet))?"
        r"(?:\s*[-]?\s*(?P<inches>\d{1,2})(?:\s*(?:\"|in|inch|inches))?)?\s*$",
        re.IGNORECASE,
    )
    match = pattern.match(raw)
    if not match:
        match = pattern.match(normalized)
    if not match:
        return np.nan
    feet = float(match.group("feet"))
    inches_str = match.group("inches")
    inches = float(inches_str) if inches_str is not None else 0.0
    return feet * 12.0 + inches


def parse_weight_to_lbs(weight_str: str) -> float:
    """
    Convert a weight string (e.g., "170 lbs.", "155") to pounds.
    Returns NaN when parsing fails.
    """
    if not isinstance(weight_str, str):
        return np.nan
    raw = weight_str.strip().lower()
    if not raw or _is_missing_token(raw):
        return np.nan
    match = re.search(r"(\d+(?:\.\d+)?)", raw)
    if not match:
        return np.nan
    return float(match.group(1))


def parse_reach_to_in(reach_str: str) -> float:
    """
    Convert a reach string (e.g., '74"', '79 in', '79') to inches.
    Returns NaN when parsing fails.
    """
    if not isinstance(reach_str, str):
        return np.nan
    raw = reach_str.strip().lower()
    if not raw or _is_missing_token(raw):
        return np.nan
    raw = raw.replace("″", '"')
    match = re.search(r"(\d+(?:\.\d+)?)", raw)
    if not match:
        return np.nan
    return float(match.group(1))


def parse_time_to_seconds(t: str) -> float:
    """
    Convert a time string in MM:SS format to total seconds.
    Returns NaN when parsing fails.
    """
    if not isinstance(t, str):
        return np.nan
    raw = t.strip()
    if not raw or _is_missing_token(raw.lower()):
        return np.nan
    match = re.match(r"^\s*(\d{1,2}):(\d{2})\s*$", raw)
    if not match:
        return np.nan
    minutes = int(match.group(1))
    seconds = int(match.group(2))
    if seconds >= 60:
        return np.nan
    return float(minutes * 60 + seconds)


def _standardize_text(series: pd.Series) -> pd.Series:
    return series.apply(lambda x: x.strip() if isinstance(x, str) else x)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw UFC fight data and compute engineered features.
    """
    required_columns = [
        "event",
        "bout",
        "fighter1_name",
        "fighter2_name",
        "winner",
        "fighter1_sig_str_landed",
        "fighter2_sig_str_landed",
        "fighter1_sig_str_attempted",
        "fighter2_sig_str_attempted",
        "fighter1_td_landed",
        "fighter2_td_landed",
        "fighter1_kd",
        "fighter2_kd",
        "fighter1_ctrl_seconds",
        "fighter2_ctrl_seconds",
    ]
    missing_required = [col for col in required_columns if col not in df.columns]
    if missing_required:
        raise ValueError(
            f"Missing required columns: {', '.join(sorted(missing_required))}"
        )

    df_proc = df.copy()

    text_columns = ["winner", "fighter1_name", "fighter2_name"]
    for col in text_columns:
        df_proc[col] = _standardize_text(df_proc[col])

    anthropometric_sources = [
        ("fighter1_height", "f1_height_in", parse_height_to_in),
        ("fighter2_height", "f2_height_in", parse_height_to_in),
        ("fighter1_weight", "f1_weight_lb", parse_weight_to_lbs),
        ("fighter2_weight", "f2_weight_lb", parse_weight_to_lbs),
        ("fighter1_reach", "f1_reach_in", parse_reach_to_in),
        ("fighter2_reach", "f2_reach_in", parse_reach_to_in),
    ]
    for src, dest, parser in anthropometric_sources:
        if src in df_proc.columns:
            df_proc[dest] = df_proc[src].apply(parser)
        else:
            df_proc[dest] = np.nan

    stats_columns = [
        "fighter1_sig_str_landed",
        "fighter2_sig_str_landed",
        "fighter1_td_landed",
        "fighter2_td_landed",
        "fighter1_kd",
        "fighter2_kd",
        "fighter1_ctrl_seconds",
        "fighter2_ctrl_seconds",
        "fighter1_sig_str_attempted",
        "fighter2_sig_str_attempted",
    ]
    for col in stats_columns:
        if col not in df_proc.columns:
            df_proc[col] = 0
    df_proc[stats_columns] = df_proc[stats_columns].apply(
        pd.to_numeric, errors="coerce"
    ).fillna(0.0)

    winner_normalized = df_proc["winner"].apply(
        lambda x: x.lower() if isinstance(x, str) else ""
    )
    invalid_winner_mask = winner_normalized.isin({"", "nc", "n/c", "draw"}) | (
        winner_normalized.str.contains("no contest", na=False)
    )
    df_proc = df_proc[~invalid_winner_mask].copy()

    df_proc["win"] = np.where(
        df_proc["winner"] == df_proc["fighter1_name"],
        1,
        np.where(
            df_proc["winner"] == df_proc["fighter2_name"],
            0,
            np.nan,
        ),
    )
    df_proc = df_proc.dropna(subset=["win"])
    df_proc["win"] = df_proc["win"].astype(int)

    df_proc["sig_str_diff"] = (
        df_proc["fighter1_sig_str_landed"] - df_proc["fighter2_sig_str_landed"]
    )
    df_proc["td_diff"] = df_proc["fighter1_td_landed"] - df_proc["fighter2_td_landed"]
    df_proc["kd_diff"] = df_proc["fighter1_kd"] - df_proc["fighter2_kd"]
    df_proc["ctrl_diff"] = (
        df_proc["fighter1_ctrl_seconds"] - df_proc["fighter2_ctrl_seconds"]
    )
    df_proc["reach_diff_in"] = df_proc["f1_reach_in"] - df_proc["f2_reach_in"]
    df_proc["height_diff_in"] = df_proc["f1_height_in"] - df_proc["f2_height_in"]
    df_proc["weight_diff_lb"] = df_proc["f1_weight_lb"] - df_proc["f2_weight_lb"]
    df_proc["sig_acc_f1"] = df_proc["fighter1_sig_str_landed"] / np.maximum(
        df_proc["fighter1_sig_str_attempted"], 1.0
    )
    df_proc["sig_acc_f2"] = df_proc["fighter2_sig_str_landed"] / np.maximum(
        df_proc["fighter2_sig_str_attempted"], 1.0
    )
    df_proc["sig_acc_diff"] = df_proc["sig_acc_f1"] - df_proc["sig_acc_f2"]

    identifiers = ["event", "bout", "fighter1_name", "fighter2_name", "winner"]
    missing_identifiers = [col for col in identifiers if col not in df_proc.columns]
    if missing_identifiers:
        raise ValueError(
            f"Missing required identifier columns: {', '.join(sorted(missing_identifiers))}"
        )

    export_columns = identifiers + FEATURES + ["win"]
    return df_proc[export_columns].reset_index(drop=True)


def train_and_eval(X: np.ndarray, y: np.ndarray, feature_names: List[str]) -> Dict[str, Dict[str, Any]]:
    """
    Train baseline models and evaluate them, printing key metrics.
    """
    unique_classes = np.unique(y)
    if unique_classes.size < 2:
        raise ValueError("At least two classes are required for model training.")

    stratify_param: Any = y
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.30,
            random_state=42,
            stratify=stratify_param,
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.30, random_state=42, stratify=None
        )

    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, solver="lbfgs"),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=400, max_depth=None, random_state=42, n_jobs=-1
        ),
    }

    results: Dict[str, Dict[str, Any]] = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        balanced_acc = balanced_accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0
        )

        metrics = {
            "accuracy": accuracy,
            "balanced_accuracy": balanced_acc,
            "precision_macro": precision,
            "recall_macro": recall,
            "f1_macro": f1,
        }
        results[name] = {"model": model, "metrics": metrics}

        print(f"\n{name}")
        print(f"  Test accuracy: {accuracy:.3f}")
        print(f"  Balanced accuracy: {balanced_acc:.3f}")
        print(f"  Precision (macro): {precision:.3f}")
        print(f"  Recall (macro): {recall:.3f}")
        print(f"  F1 (macro): {f1:.3f}")

        if name == "LogisticRegression":
            coefs = model.coef_.ravel()
            print("  Coefficients:")
            for feature, coef in zip(feature_names, coefs):
                print(f"    {feature:<18} {coef:+.4f}")
        else:
            importances = model.feature_importances_
            sorted_pairs = sorted(
                zip(feature_names, importances), key=lambda x: x[1], reverse=True
            )
            print("  Feature importances:")
            for feature, importance in sorted_pairs:
                print(f"    {feature:<18} {importance:.4f}")

    return results


def main() -> None:
    data_path = os.path.join("data", "ufc_combined.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Input CSV not found at {data_path}")

    df_raw = pd.read_csv(data_path)
    raw_shape = df_raw.shape

    features_df = build_features(df_raw)
    cleaned_shape = features_df.shape
    rows_dropped = raw_shape[0] - cleaned_shape[0]

    processed_dir = os.path.join("data", "processed")
    os.makedirs(processed_dir, exist_ok=True)
    processed_path = os.path.join(processed_dir, "ufc_features.csv")
    features_df.to_csv(processed_path, index=False)

    X = features_df[FEATURES].fillna(0.0).values
    y = features_df["win"].values

    results = train_and_eval(X, y, FEATURES)

    best_name, best_info = max(
        results.items(), key=lambda item: (item[1]["metrics"]["accuracy"], item[0])
    )
    best_model = best_info["model"]

    models_dir = os.path.join("models")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "ufc_baseline.pkl")
    joblib.dump(best_model, model_path)
    print(f"\nSaved best model: {best_name} -> {model_path}")

    print("\nSummary:")
    print(f"  Raw dataset shape: {raw_shape}")
    print(f"  Cleaned feature dataset shape: {cleaned_shape}")
    print(f"  Rows dropped due to invalid outcomes: {rows_dropped}")
    print(f"  Feature columns: {', '.join(FEATURES)}")
    for name, info in results.items():
        metrics = info["metrics"]
        print(
            f"  {name}: acc={metrics['accuracy']:.3f}, "
            f"bal_acc={metrics['balanced_accuracy']:.3f}, "
            f"prec={metrics['precision_macro']:.3f}, "
            f"rec={metrics['recall_macro']:.3f}, "
            f"f1={metrics['f1_macro']:.3f}"
        )
    print(f"  Model saved to: {model_path}")
    print(f"  Processed features saved to: {processed_path}")


if __name__ == "__main__":
    main()
