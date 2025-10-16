## Authored by Aftab Shaikh
## This is a ML model trained on UFC Data to determine W/L between two fighters

import os
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from process_and_train import (
    FEATURES, # feature names in the trained model
    parse_height_to_in,
    parse_reach_to_in,
    parse_weight_to_lbs,
)

DATA_PATH = os.path.join("data", "ufc_combined.csv") # raw combined fights+fighters CSV
PROCESSED_PATH = os.path.join("data", "processed", "ufc_features.csv") # features you trained on
MODEL_PATH = os.path.join("models", "ufc_baseline.pkl") 

STAT_COLUMNS = [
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


def prepare_dataset(data_path: str) -> pd.DataFrame:
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Raw data not found at {data_path}")

    df = pd.read_csv(data_path)  # load raw combined CSV
    for col in ["winner", "fighter1_name", "fighter2_name"]:
        df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

    for col in STAT_COLUMNS:
        if col not in df.columns:
            df[col] = 0

    df[STAT_COLUMNS] = df[STAT_COLUMNS].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    attempt_columns = [
        "fighter1_sig_str_attempted",
        "fighter2_sig_str_attempted",
    ]
    for col in attempt_columns:
        if col not in df.columns:
            df[col] = 0.0

    anthropometrics = [
        ("fighter1_height", "f1_height_in", parse_height_to_in),
        ("fighter2_height", "f2_height_in", parse_height_to_in),
        ("fighter1_weight", "f1_weight_lb", parse_weight_to_lbs),
        ("fighter2_weight", "f2_weight_lb", parse_weight_to_lbs),
        ("fighter1_reach", "f1_reach_in", parse_reach_to_in),
        ("fighter2_reach", "f2_reach_in", parse_reach_to_in),
    ]
    for src, dest, parser in anthropometrics:
        if src in df.columns:
            df[dest] = df[src].apply(parser)
        else:
            df[dest] = np.nan

    return df


def build_fighter_profiles(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        rec1 = _row_to_record(row, "fighter1", "fighter2", "f1")
        rec2 = _row_to_record(row, "fighter2", "fighter1", "f2")
        if rec1:
            records.append(rec1)
        if rec2:
            records.append(rec2)

    if not records:
        raise ValueError("Fighter profiles could not be created from the dataset.")

    records_df = pd.DataFrame(records)
    profiles: Dict[str, Dict[str, Any]] = {}

    for fighter, group in records_df.groupby("fighter_name"):
        fights = int(group.shape[0])
        wins = int(group["win"].sum())
        losses = fights - wins
        stat_means = group.mean(numeric_only=True)

        profile = {
            "fights": fights,
            "wins": wins,
            "losses": losses,
            "win_rate": wins / fights if fights else np.nan,
            "sig_str_landed": stat_means.get("sig_str_landed", 0.0),
            "sig_str_attempted": stat_means.get("sig_str_attempted", 0.0),
            "td_landed": stat_means.get("td_landed", 0.0),
            "kd": stat_means.get("kd", 0.0),
            "ctrl_seconds": stat_means.get("ctrl_seconds", 0.0),
            "height_in": group["height_in"].dropna().mean(),
            "weight_lb": group["weight_lb"].dropna().mean(),
            "reach_in": group["reach_in"].dropna().mean(),
        }

        attempts = profile["sig_str_attempted"]
        profile["sig_acc"] = (
            profile["sig_str_landed"] / attempts if attempts and not np.isnan(attempts) else 0.0
        )

        profiles[fighter] = profile

    return profiles


def _row_to_record(row: pd.Series, fighter_prefix: str, opp_prefix: str, short_prefix: str) -> Optional[Dict[str, Any]]:
    name_key = f"{fighter_prefix}_name"
    fighter_name = row.get(name_key)
    if not isinstance(fighter_name, str) or not fighter_name:
        return None
    # build a per-fighter record from that row

    record: Dict[str, Any] = {
        "fighter_name": fighter_name,
        "sig_str_landed": row.get(f"{fighter_prefix}_sig_str_landed", 0.0),
        "sig_str_attempted": row.get(f"{fighter_prefix}_sig_str_attempted", 0.0),
        "td_landed": row.get(f"{fighter_prefix}_td_landed", 0.0),
        "kd": row.get(f"{fighter_prefix}_kd", 0.0),
        "ctrl_seconds": row.get(f"{fighter_prefix}_ctrl_seconds", 0.0),
        "height_in": row.get(f"{short_prefix}_height_in", np.nan),
        "weight_lb": row.get(f"{short_prefix}_weight_lb", np.nan),
        "reach_in": row.get(f"{short_prefix}_reach_in", np.nan),
        "win": 1 if row.get("winner") == fighter_name else 0,
    }
    return record


def prompt_for_fighter(profiles: Dict[str, Dict[str, Any]], prompt_text: str) -> Optional[str]:
    while True:
        try:
            query = input(prompt_text).strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            return None

        if not query:
            return None

        normalized = query.lower()
        exact_matches = [name for name in profiles if name.lower() == normalized]
        if exact_matches:
            return exact_matches[0]

        partial_matches = [name for name in profiles if normalized in name.lower()]
        if not partial_matches:
            print("  No fighters matched that name. Please try again.")
            continue

        if len(partial_matches) == 1:
            return partial_matches[0]

        print("  Multiple fighters matched:")
        for idx, name in enumerate(partial_matches, start=1):
            print(f"    {idx}. {name}")

        selection = input("  Select a fighter by number (or press Enter to search again): ").strip()
        if selection.isdigit():
            idx = int(selection)
            if 1 <= idx <= len(partial_matches):
                return partial_matches[idx - 1]
        elif selection:
            query = selection
        # Loop again for a new attempt if selection is empty or invalid.


def compute_feature_diffs(f1: Dict[str, Any], f2: Dict[str, Any]) -> Dict[str, float]:
    diffs = {
        "sig_str_diff": _safe_number(f1.get("sig_str_landed")) - _safe_number(f2.get("sig_str_landed")),
        "td_diff": _safe_number(f1.get("td_landed")) - _safe_number(f2.get("td_landed")),
        "kd_diff": _safe_number(f1.get("kd")) - _safe_number(f2.get("kd")),
        "ctrl_diff": _safe_number(f1.get("ctrl_seconds")) - _safe_number(f2.get("ctrl_seconds")),
        "reach_diff_in": _safe_number(f1.get("reach_in")) - _safe_number(f2.get("reach_in")),
        "height_diff_in": _safe_number(f1.get("height_in")) - _safe_number(f2.get("height_in")),
        "weight_diff_lb": _safe_number(f1.get("weight_lb")) - _safe_number(f2.get("weight_lb")),
        "sig_acc_diff": _safe_number(f1.get("sig_acc")) - _safe_number(f2.get("sig_acc")),
    }
    return diffs


def _safe_number(value: Any) -> float:
    if value is None:
        return 0.0
    try:
        if isinstance(value, float) and np.isnan(value):
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0

    # build a 2D array in the exact FEATURES order
def feature_vector_from_diffs(diffs: Dict[str, float]) -> np.ndarray:
    return np.array([_safe_number(diffs.get(feature)) for feature in FEATURES], dtype=float).reshape(1, -1)


def display_matchup(
    name1: str,
    profile1: Dict[str, Any],
    name2: str,
    profile2: Dict[str, Any],
    prob_rf_f1: float,
    prob_lr_f1: float,
    prob_final_f1: float,
    diffs: Dict[str, float],
) -> None:
    print("\n" + "=" * 60)
    print(f"{name1} vs {name2}")
    print("=" * 60)
    print_profile(name1, profile1)
    print_profile(name2, profile2)
    prob_final_f2 = 1.0 - prob_final_f1
    prob_rf_f2 = 1.0 - prob_rf_f1
    prob_lr_f2 = 1.0 - prob_lr_f1
    print("\nPredicted win probability (fighter1 perspective):")
    print(f"  Ensemble: {prob_final_f1:.1%} / {name2}: {prob_final_f2:.1%}")
    print(f"    RandomForest: {prob_rf_f1:.1%} / {name2}: {prob_rf_f2:.1%}")
    print(f"    LogisticRegression: {prob_lr_f1:.1%} / {name2}: {prob_lr_f2:.1%}")
    print("\nFeature differences (fighter 1 minus fighter 2):")
    for feature in FEATURES:
        print(f"  {feature}: {diffs[feature]:.3f}")
    if abs(prob_final_f1 - prob_final_f2) < 0.01:
        print("\nProjected outcome: too close to call (probabilities nearly even)")
    else:
        projected_winner = name1 if prob_final_f1 > prob_final_f2 else name2
        projected_prob = prob_final_f1 if projected_winner == name1 else prob_final_f2
        print(f"\nProjected winner: {projected_winner} ({projected_prob:.1%} win probability)")
    print("=" * 60 + "\n")


def print_profile(name: str, profile: Dict[str, Any]) -> None:
    wins = profile["wins"]
    losses = profile["losses"]
    fights = profile["fights"]
    win_rate = profile["win_rate"]
    sig_landed = profile["sig_str_landed"]
    sig_attempted = profile["sig_str_attempted"]
    sig_acc = profile["sig_acc"]
    print(f"\n{name}")
    if fights:
        if np.isnan(win_rate):
            print(f"  Record in dataset: {wins}-{losses} (win rate N/A)")
        else:
            print(f"  Record in dataset: {wins}-{losses} ({win_rate:.1%} win rate)")
    else:
        print("  No recorded fights.")
    print(
        "  Avg significant strikes landed/attempted: "
        f"{sig_landed:.2f} / {sig_attempted:.2f} (accuracy {sig_acc:.1%})"
    )
    print(
        "  Avg takedowns landed: "
        f"{profile['td_landed']:.2f} | Avg knockdowns: {profile['kd']:.2f} | "
        f"Avg control: {_format_seconds(profile['ctrl_seconds'])}"
    )
    print(
        "  Height: "
        f"{_format_height(profile['height_in'])} | Reach: {_format_reach(profile['reach_in'])} | "
        f"Weight: {_format_weight(profile['weight_lb'])}"
    )


def _format_height(inches: Any) -> str:
    if not isinstance(inches, (int, float)) or np.isnan(inches):
        return "N/A"
    feet = int(inches // 12)
    remainder = inches - feet * 12
    return f"{feet}' {remainder:.1f}\""


def _format_reach(inches: Any) -> str:
    if not isinstance(inches, (int, float)) or np.isnan(inches):
        return "N/A"
    return f"{inches:.1f}\""


def _format_weight(pounds: Any) -> str:
    if not isinstance(pounds, (int, float)) or np.isnan(pounds):
        return "N/A"
    return f"{pounds:.1f} lb"


def _format_seconds(seconds: Any) -> str:
    if not isinstance(seconds, (int, float)) or np.isnan(seconds):
        return "N/A"
    return f"{seconds:.1f}s"


def load_models(model_path: str, features_path: str) -> Tuple[Any, LogisticRegression]:
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run process_and_train.py first."
        )
    rf_model = joblib.load(model_path)

    if not os.path.exists(features_path):
        raise FileNotFoundError(
            f"Processed features not found at {features_path}. Run process_and_train.py first."
        )
    features_df = pd.read_csv(features_path)
    missing_cols = [col for col in FEATURES + ["win"] if col not in features_df.columns]
    if missing_cols:
        raise ValueError(
            "Processed features data is missing required columns: "
            f"{', '.join(sorted(missing_cols))}"
        )

    X = features_df[FEATURES].fillna(0.0).values
    y = features_df["win"].values
    log_reg = LogisticRegression(max_iter=2000, solver="lbfgs")
    log_reg.fit(X, y)

    return rf_model, log_reg


def main() -> None:
    rf_model, log_reg_model = load_models(MODEL_PATH, PROCESSED_PATH)
    df = prepare_dataset(DATA_PATH)
    profiles = build_fighter_profiles(df)
    class_to_index_rf = {cls: idx for idx, cls in enumerate(getattr(rf_model, "classes_", [0, 1]))}
    prob_index_rf = class_to_index_rf.get(1, 1)
    class_to_index_lr = {cls: idx for idx, cls in enumerate(getattr(log_reg_model, "classes_", [0, 1]))}
    prob_index_lr = class_to_index_lr.get(1, 1)

    print("UFC matchup predictor")
    print("Enter fighter names to see matchup stats and win probabilities.")
    print("Press Enter at any prompt to quit.\n")

    while True:
        fighter1_name = prompt_for_fighter(profiles, "Fighter 1 name: ")
        if not fighter1_name:
            break
        fighter2_name = prompt_for_fighter(profiles, "Fighter 2 name: ")
        if not fighter2_name:
            break
        if fighter1_name == fighter2_name:
            print("Please choose two different fighters.")
            continue

        profile1 = profiles[fighter1_name]
        profile2 = profiles[fighter2_name]
        diffs_forward = compute_feature_diffs(profile1, profile2)
        diffs_reverse = compute_feature_diffs(profile2, profile1)

        feature_vector_forward = feature_vector_from_diffs(diffs_forward)
        feature_vector_reverse = feature_vector_from_diffs(diffs_reverse)

        probabilities_rf_fwd = rf_model.predict_proba(feature_vector_forward)[0]
        probabilities_rf_rev = rf_model.predict_proba(feature_vector_reverse)[0]
        prob_rf_forward = probabilities_rf_fwd[prob_index_rf]
        prob_rf_reverse = probabilities_rf_rev[prob_index_rf]
        prob_rf_f1 = float(
            np.clip((prob_rf_forward + (1.0 - prob_rf_reverse)) / 2.0, 0.0, 1.0)
        )

        probabilities_lr_fwd = log_reg_model.predict_proba(feature_vector_forward)[0]
        probabilities_lr_rev = log_reg_model.predict_proba(feature_vector_reverse)[0]
        prob_lr_forward = probabilities_lr_fwd[prob_index_lr]
        prob_lr_reverse = probabilities_lr_rev[prob_index_lr]
        prob_lr_f1 = float(
            np.clip((prob_lr_forward + (1.0 - prob_lr_reverse)) / 2.0, 0.0, 1.0)
        )

        prob_final_f1 = float(np.clip((prob_rf_f1 + prob_lr_f1) / 2.0, 0.05, 0.95))

        display_matchup(
            fighter1_name,
            profile1,
            fighter2_name,
            profile2,
            prob_rf_f1,
            prob_lr_f1,
            prob_final_f1,
            diffs_forward,
        )

    print("See ya later alligator.")


if __name__ == "__main__":
    main()
