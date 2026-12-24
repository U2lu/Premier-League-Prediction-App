
from pathlib import Path

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    classification_report,
)

from xgboost import XGBClassifier


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "premier_league_advanced_features.csv"

RANDOM_STATE = 42
MAX_REST_DAYS = 30

LABEL_MAP = {"D": 0, "H": 1, "A": 2}
LABEL_NAMES = ["Draw", "Home Win", "Away Win"]


# ==================================================
# 2. FEATURES
# ==================================================

FEATURES = [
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


# ==================================================
# 3. LOAD DATA
# ==================================================

print("\nLoading advanced feature dataset...")

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])

df.sort_values(
    ["date", "fixture_id"],
    inplace=True
)

df.reset_index(drop=True, inplace=True)

df["home_rest_days"] = df["home_rest_days"].clip(
    upper=MAX_REST_DAYS
)

df["away_rest_days"] = df["away_rest_days"].clip(
    upper=MAX_REST_DAYS
)

df["target"] = df["match_outcome"].map(LABEL_MAP)

if df["target"].isna().any():
    raise ValueError("Unexpected match outcome found.")

if df[FEATURES].isna().any().any():
    raise ValueError("Missing feature values detected.")

train_df = df[df["season"] <= 2022].copy()
test_df = df[df["season"] >= 2023].copy()

X_train = train_df[FEATURES]
X_test = test_df[FEATURES]

y_train = train_df["target"]
y_test = test_df["target"]

print(f"Training matches: {len(train_df)}")
print(f"Testing matches: {len(test_df)}")

print("\nTraining outcome distribution:")
print(train_df["match_outcome"].value_counts())

print("\nTesting outcome distribution:")
print(test_df["match_outcome"].value_counts())


# ==================================================
# 4. MODEL EVALUATION
# ==================================================

results = []


def evaluate_model(name, model, X, y, season_name="Combined"):
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    draw_precision = precision_score(
        y,
        predictions,
        labels=[0],
        average=None,
        zero_division=0,
    )[0]

    draw_recall = recall_score(
        y,
        predictions,
        labels=[0],
        average=None,
        zero_division=0,
    )[0]

    metrics = {
        "Model": name,
        "Period": season_name,
        "Accuracy": accuracy_score(y, predictions),
        "Balanced Accuracy": balanced_accuracy_score(y, predictions),
        "Macro F1": f1_score(y, predictions, average="macro"),
        "Log Loss": log_loss(y, probabilities, labels=[0, 1, 2]),
        "Draw Precision": draw_precision,
        "Draw Recall": draw_recall,
    }

    results.append(metrics)

    print("\n" + "=" * 65)
    print(f"{name} — {season_name}")
    print("=" * 65)

    for metric, value in metrics.items():
        if metric not in ["Model", "Period"]:
            print(f"{metric:<22}: {value:.4f}")

    print("\nClassification report:")

    print(
        classification_report(
            y,
            predictions,
            labels=[0, 1, 2],
            target_names=LABEL_NAMES,
            zero_division=0,
        )
    )


# ==================================================
# 5. RANDOM FOREST EXPERIMENTS
# ==================================================

print("\n\nRUNNING RANDOM FOREST EXPERIMENTS")


rf_unweighted = RandomForestClassifier(
    n_estimators=300,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

rf_unweighted.fit(X_train, y_train)

evaluate_model(
    "Random Forest Unweighted",
    rf_unweighted,
    X_test,
    y_test,
)


rf_balanced = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

rf_balanced.fit(X_train, y_train)

evaluate_model(
    "Random Forest Balanced",
    rf_balanced,
    X_test,
    y_test,
)


# ==================================================
# 6. XGBOOST EXPERIMENTS
# ==================================================

print("\n\nRUNNING XGBOOST EXPERIMENTS")


xgb_unweighted = XGBClassifier(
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

xgb_unweighted.fit(X_train, y_train)

evaluate_model(
    "XGBoost Unweighted",
    xgb_unweighted,
    X_test,
    y_test,
)


# XGBoost does not use sklearn's class_weight parameter.
# Calculate inverse-frequency sample weights instead.

class_counts = y_train.value_counts().sort_index()

total_samples = len(y_train)
number_of_classes = len(class_counts)

class_weights = {
    class_id: total_samples / (
        number_of_classes * class_counts[class_id]
    )
    for class_id in class_counts.index
}

sample_weights = y_train.map(class_weights)

print("\nXGBoost class weights:")
for class_id, weight in class_weights.items():
    print(f"{LABEL_NAMES[class_id]}: {weight:.4f}")


xgb_weighted = XGBClassifier(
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

xgb_weighted.fit(
    X_train,
    y_train,
    sample_weight=sample_weights,
)

evaluate_model(
    "XGBoost Weighted",
    xgb_weighted,
    X_test,
    y_test,
)


# ==================================================
# 7. SEASON-BY-SEASON EVALUATION
# ==================================================

print("\n\nSEASON-BY-SEASON EVALUATION")

models = {
    "RF Unweighted": rf_unweighted,
    "RF Balanced": rf_balanced,
    "XGB Unweighted": xgb_unweighted,
    "XGB Weighted": xgb_weighted,
}

for season in sorted(test_df["season"].unique()):

    season_df = test_df[test_df["season"] == season]

    season_X = season_df[FEATURES]
    season_y = season_df["target"]

    print(f"\n\nTEST SEASON: {season}/{season + 1}")

    for name, model in models.items():
        evaluate_model(
            name,
            model,
            season_X,
            season_y,
            season_name=f"{season}/{season + 1}",
        )


# ==================================================
# 8. FINAL COMPARISON
# ==================================================

results_df = pd.DataFrame(results)

combined_results = results_df[
    results_df["Period"] == "Combined"
].copy()

combined_results.sort_values(
    "Macro F1",
    ascending=False,
    inplace=True,
)

print("\n" + "=" * 90)
print("FINAL CLASS-BALANCE COMPARISON")
print("=" * 90)

print(
    combined_results[
        [
            "Model",
            "Accuracy",
            "Balanced Accuracy",
            "Macro F1",
            "Log Loss",
            "Draw Precision",
            "Draw Recall",
        ]
    ].round(4).to_string(index=False)
)

# Save all combined and seasonal results.
output_path = (
    BASE_DIR / "data" / "class_balance_experiment_results.csv"
)

results_df.to_csv(output_path, index=False)

print(f"\nFull experiment results saved to: {output_path}")

print("\nClass-balance experiment completed.")
