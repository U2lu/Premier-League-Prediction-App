
from pathlib import Path
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    classification_report,
)
from xgboost import XGBClassifier


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

ADVANCED_DATA = DATA_DIR / "premier_league_advanced_features.csv"
ORIGINAL_DATA = DATA_DIR / "premier_league_features.csv"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
MAX_REST_DAYS = 30

# Outcome mapping:
# Draw = 0, Home Win = 1, Away Win = 2
LABEL_MAP = {"D": 0, "H": 1, "A": 2}
LABEL_NAMES = ["Draw", "Home Win", "Away Win"]


# --------------------------------------------------
# 2. FEATURE LISTS
# --------------------------------------------------

BASELINE_FEATURES = [
    "home_goals_avg_5",
    "home_conceded_avg_5",
    "home_points_avg_5",
    "away_goals_avg_5",
    "away_conceded_avg_5",
    "away_points_avg_5",
] 

ADVANCED_FEATURES = [
    "home_overall_goals_avg_5",
    "home_overall_conceded_avg_5",
    "home_overall_points_avg_5",
    "home_overall_win_rate_5",
    "home_overall_goal_difference_avg_5",
    "home_venue_goals_avg_5",
    "home_venue_conceded_avg_5",
    "home_venue_points_avg_5",
    "home_venue_win_rate_5",
    "home_venue_goal_difference_avg_5",
    "home_venue_matches_available",
    "home_rest_days",

    "away_overall_goals_avg_5",
    "away_overall_conceded_avg_5",
    "away_overall_points_avg_5",
    "away_overall_win_rate_5",
    "away_overall_goal_difference_avg_5",
    "away_venue_goals_avg_5",
    "away_venue_conceded_avg_5",
    "away_venue_points_avg_5",
    "away_venue_win_rate_5",
    "away_venue_goal_difference_avg_5",
    "away_venue_matches_available",
    "away_rest_days",
]


# --------------------------------------------------
# 3. LOAD AND PREPARE DATA
# --------------------------------------------------

print("\nLoading datasets...")

advanced_df = pd.read_csv(ADVANCED_DATA)
original_df = pd.read_csv(ORIGINAL_DATA)

for df in [advanced_df, original_df]:
    df["date"] = pd.to_datetime(df["date"])
    df.sort_values(["date", "fixture_id"], inplace=True)
    df.reset_index(drop=True, inplace=True) 

print(f"Advanced dataset: {len(advanced_df)} matches")
print(f"Original dataset: {len(original_df)} matches")

# Check required columns
for column in ADVANCED_FEATURES + ["match_outcome", "season"]:
    if column not in advanced_df.columns:
        raise ValueError(f"Missing advanced dataset column: {column}")

for column in BASELINE_FEATURES + ["match_outcome", "season"]:
    if column not in original_df.columns:
        raise ValueError(f"Missing original dataset column: {column}")

# Cap rest days consistently before training.
advanced_df["home_rest_days"] = (
    advanced_df["home_rest_days"].clip(upper=MAX_REST_DAYS)
)
advanced_df["away_rest_days"] = (
    advanced_df["away_rest_days"].clip(upper=MAX_REST_DAYS)
)

# Convert outcome labels to numbers.
advanced_df["target"] = advanced_df["match_outcome"].map(LABEL_MAP)
original_df["target"] = original_df["match_outcome"].map(LABEL_MAP)

if advanced_df["target"].isna().any():
    raise ValueError("Unexpected outcome labels in advanced dataset.")

if original_df["target"].isna().any():
    raise ValueError("Unexpected outcome labels in original dataset.")


# --------------------------------------------------
# 4. CHRONOLOGICAL TRAIN/TEST SPLIT
# --------------------------------------------------

# Train on seasons 2015–2022.
# Test on seasons 2023–2024.

advanced_train = advanced_df[advanced_df["season"] <= 2022].copy()
advanced_test = advanced_df[advanced_df["season"] >= 2023].copy()

original_train = original_df[original_df["season"] <= 2022].copy()
original_test = original_df[original_df["season"] >= 2023].copy()

# Ensure both datasets contain exactly the same test fixtures.
advanced_test_ids = set(advanced_test["fixture_id"])
original_test_ids = set(original_test["fixture_id"])

if advanced_test_ids != original_test_ids:
    raise ValueError("Original and advanced test fixtures do not match.")

if set(advanced_train["fixture_id"]) != set(original_train["fixture_id"]):
    raise ValueError("Original and advanced training fixtures do not match.")

print("\nChronological split:")
print(f"Training matches: {len(advanced_train)}")
print(f"Testing matches:  {len(advanced_test)}")

print("\nTraining seasons:")
print(sorted(advanced_train["season"].unique()))

print("\nTesting seasons:")
print(sorted(advanced_test["season"].unique()))


# --------------------------------------------------
# 5. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_model(name, model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(f"Accuracy:          {accuracy_score(y_test, predictions):.4f}")
    print(
        f"Balanced accuracy: "
        f"{balanced_accuracy_score(y_test, predictions):.4f}"
    )
    print(f"Macro F1:          {f1_score(y_test, predictions, average='macro'):.4f}")
    print(f"Log loss:          {log_loss(y_test, probabilities, labels=[0, 1, 2]):.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2],
            target_names=LABEL_NAMES,
            zero_division=0,
        )
    )

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
        "macro_f1": f1_score(y_test, predictions, average="macro"),
        "log_loss": log_loss(
            y_test, probabilities, labels=[0, 1, 2]
        ),
    }


# --------------------------------------------------
# 6. TRAIN ORIGINAL RANDOM FOREST BENCHMARK
# --------------------------------------------------

print("\nTraining original-feature Random Forest...")

X_baseline_train = original_train[BASELINE_FEATURES]
X_baseline_test = original_test[BASELINE_FEATURES]

y_baseline_train = original_train["target"]
y_baseline_test = original_test["target"]

baseline_rf = RandomForestClassifier(
    n_estimators=300,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

baseline_rf.fit(X_baseline_train, y_baseline_train)

baseline_results = evaluate_model(
    "ORIGINAL RANDOM FOREST — 6 FEATURES",
    baseline_rf,
    X_baseline_test,
    y_baseline_test,
)


# --------------------------------------------------
# 7. TRAIN ADVANCED RANDOM FOREST
# --------------------------------------------------

print("\nTraining advanced Random Forest...")

X_train = advanced_train[ADVANCED_FEATURES]
X_test = advanced_test[ADVANCED_FEATURES]

y_train = advanced_train["target"]
y_test = advanced_test["target"]

advanced_rf = RandomForestClassifier(
    n_estimators=300,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

advanced_rf.fit(X_train, y_train)

advanced_rf_results = evaluate_model(
    "ADVANCED RANDOM FOREST — 24 FEATURES",
    advanced_rf,
    X_test,
    y_test,
)

joblib.dump(
    advanced_rf,
    MODEL_DIR / "advanced_random_forest.pkl"
)

print("Advanced Random Forest saved.")


# --------------------------------------------------
# 8. TRAIN ADVANCED XGBOOST
# --------------------------------------------------

print("\nTraining advanced XGBoost...")

advanced_xgb = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    tree_method="hist",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

advanced_xgb.fit(X_train, y_train)

advanced_xgb_results = evaluate_model(
    "ADVANCED XGBOOST — 24 FEATURES",
    advanced_xgb,
    X_test,
    y_test,
)

joblib.dump(
    advanced_xgb,
    MODEL_DIR / "advanced_xgboost.pkl"
)

print("Advanced XGBoost saved.")


# --------------------------------------------------
# 9. COMPARE ALL MODELS
# --------------------------------------------------

comparison = pd.DataFrame(
    {
        "Original Random Forest": baseline_results,
        "Advanced Random Forest": advanced_rf_results,
        "Advanced XGBoost": advanced_xgb_results,
    }
).T

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

print(comparison.round(4).to_string())

print("\nInterpretation:")
print("- Higher accuracy, balanced accuracy and macro F1 are better.")
print("- Lower log loss is better.")
print("- Compare all four metrics, not accuracy alone.")


# --------------------------------------------------
# 10. ADVANCED RANDOM FOREST FEATURE IMPORTANCE
# --------------------------------------------------

importance = pd.DataFrame(
    {
        "feature": ADVANCED_FEATURES,
        "importance": advanced_rf.feature_importances_,
    }
).sort_values("importance", ascending=False)

print("\nTop 15 Advanced Random Forest Features:")
print(importance.head(15).to_string(index=False))

importance.to_csv(
    DATA_DIR / "advanced_feature_importance.csv",
    index=False
)

print("\nFeature importance saved.")

print("\nAdvanced model training completed.")
