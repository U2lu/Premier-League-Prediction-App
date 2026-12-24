from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)

from xgboost import XGBClassifier


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

DATA_PATH = DATA_DIR / "premier_league_advanced_features.csv"

PREDICTIONS_PATH = DATA_DIR / "temporal_class_predictions.csv"
METRICS_PATH = DATA_DIR / "temporal_class_metrics.csv"

RANDOM_STATE = 42
MAX_REST_DAYS = 30

# 0 = Draw, 1 = Home Win, 2 = Away Win
LABEL_MAP = {
    "D": 0,
    "H": 1,
    "A": 2,
}

LABEL_NAMES = ["Draw", "Home Win", "Away Win"]

VALIDATION_SEASONS = [2020, 2021, 2022, 2023, 2024]

# Only the five selected configurations.
EXPERIMENTS = [
    ("Random Forest", 1.0),
    ("Random Forest", 1.5),
    ("Random Forest", 2.0),
    ("Random Forest", 2.5),
    ("XGBoost", 1.5),
]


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
# 3. MODEL FACTORIES
# ==================================================

def create_random_forest(draw_weight):
    return RandomForestClassifier(
        n_estimators=250,
        class_weight={
            0: draw_weight,
            1: 1.0,
            2: 1.0,
        },
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def create_xgboost():
    return XGBClassifier(
        n_estimators=250,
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


# ==================================================
# 4. LOAD AND VALIDATE DATA
# ==================================================

print("\nLoading advanced feature dataset...")

df = pd.read_csv(DATA_PATH)

required_columns = [
    "fixture_id",
    "date",
    "season",
    "home_team",
    "away_team",
    "match_outcome",
    *FEATURES,
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["date"] = pd.to_datetime(df["date"])

df.sort_values(
    ["date", "fixture_id"],
    inplace=True,
)

df.reset_index(drop=True, inplace=True)

df["target"] = df["match_outcome"].map(LABEL_MAP)

if df["target"].isna().any():
    raise ValueError("Unexpected match outcome found.")

df["target"] = df["target"].astype(int)

if df[FEATURES].isna().any().any():
    raise ValueError("Missing feature values detected.")

# Match the rest-day treatment used in temporal validation.
df["home_rest_days"] = df["home_rest_days"].clip(
    upper=MAX_REST_DAYS
)

df["away_rest_days"] = df["away_rest_days"].clip(
    upper=MAX_REST_DAYS
)

available_seasons = sorted(df["season"].unique())

for season in VALIDATION_SEASONS:
    if season not in available_seasons:
        raise ValueError(
            f"Validation season {season} is missing."
        )

print(f"Total matches: {len(df)}")
print(f"Available seasons: {available_seasons}")


# ==================================================
# 5. WALK-FORWARD PREDICTIONS
# ==================================================

prediction_records = []

total_runs = len(VALIDATION_SEASONS) * len(EXPERIMENTS)
completed_runs = 0

for validation_season in VALIDATION_SEASONS:

    print("\n" + "=" * 75)
    print(f"VALIDATION SEASON: {validation_season}/{validation_season + 1}")
    print("=" * 75)

    # Train only on seasons before the validation season.
    train_df = df[
        df["season"] < validation_season
    ].copy()

    validation_df = df[
        df["season"] == validation_season
    ].copy()

    if train_df.empty or validation_df.empty:
        raise ValueError(
            f"Empty training or validation data for {validation_season}."
        )

    X_train = train_df[FEATURES]
    y_train = train_df["target"]

    X_val = validation_df[FEATURES]
    y_val = validation_df["target"]

    print(f"Training matches: {len(train_df)}")
    print(f"Validation matches: {len(validation_df)}")

    for model_type, draw_weight in EXPERIMENTS:

        completed_runs += 1

        print(
            f"\n[{completed_runs}/{total_runs}] "
            f"{model_type} | Draw weight: {draw_weight}"
        )

        # ------------------------------
        # TRAIN MODEL
        # ------------------------------

        if model_type == "Random Forest":

            model = create_random_forest(draw_weight)

            model.fit(X_train, y_train)

        else:

            model = create_xgboost()

            sample_weights = np.where(
                y_train.to_numpy() == 0,
                draw_weight,
                1.0,
            )

            model.fit(
                X_train,
                y_train,
                sample_weight=sample_weights,
            )

        # ------------------------------
        # GENERATE PREDICTIONS
        # ------------------------------

        predictions = np.asarray(
            model.predict(X_val)
        ).astype(int)

        probabilities = np.asarray(
            model.predict_proba(X_val),
            dtype=np.float64,
        )

        # Ensure probability columns are ordered:
        # Draw, Home Win, Away Win.

        model_classes = np.asarray(model.classes_)

        column_order = [
            list(model_classes).index(label)
            for label in [0, 1, 2]
        ]

        probabilities = probabilities[:, column_order]

        if probabilities.shape[1] != 3:
            raise ValueError("Expected three probability columns.")

        if not np.isfinite(probabilities).all():
            raise ValueError("Invalid probability values detected.")

        if (probabilities < 0).any():
            raise ValueError("Negative probability detected.")

        row_sums = probabilities.sum(axis=1, keepdims=True)

        if (row_sums <= 0).any():
            raise ValueError("Invalid probability row detected.")

        probabilities = probabilities / row_sums

        # ------------------------------
        # SAVE EACH MATCH PREDICTION
        # ------------------------------

        for index, (_, match) in enumerate(
            validation_df.iterrows()
        ):

            actual = int(y_val.iloc[index])
            predicted = int(predictions[index])

            prediction_records.append({
                "Model": model_type,
                "Draw Weight": draw_weight,
                "Season": validation_season,
                "Fixture ID": match["fixture_id"],
                "Date": match["date"],
                "Home Team": match["home_team"],
                "Away Team": match["away_team"],
                "Actual": LABEL_NAMES[actual],
                "Predicted": LABEL_NAMES[predicted],
                "Actual Code": actual,
                "Predicted Code": predicted,
                "Draw Probability": probabilities[index][0],
                "Home Win Probability": probabilities[index][1],
                "Away Win Probability": probabilities[index][2],
            })

        print("Predictions saved for this validation fold.")


# ==================================================
# 6. CLASS-SPECIFIC EVALUATION
# ==================================================

predictions_df = pd.DataFrame(prediction_records)

if predictions_df.empty:
    raise ValueError("No prediction records were generated.")

metrics_records = []

print("\n\n" + "=" * 90)
print("CLASS-SPECIFIC PERFORMANCE")
print("=" * 90)

for model_type, draw_weight in EXPERIMENTS:

    subset = predictions_df[
        (predictions_df["Model"] == model_type)
        & (predictions_df["Draw Weight"] == draw_weight)
    ]

    y_true = subset["Actual Code"]
    y_pred = subset["Predicted Code"]

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )

    print("\n" + "-" * 75)
    print(f"{model_type} | Draw weight: {draw_weight}")
    print("-" * 75)

    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=LABEL_NAMES,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2],
    )

    print("Confusion matrix:")
    print("Rows = Actual | Columns = Predicted")
    print(pd.DataFrame(
        matrix,
        index=LABEL_NAMES,
        columns=LABEL_NAMES,
    ))

    for class_name in LABEL_NAMES:

        metrics_records.append({
            "Model": model_type,
            "Draw Weight": draw_weight,
            "Class": class_name,
            "Precision": report[class_name]["precision"],
            "Recall": report[class_name]["recall"],
            "F1 Score": report[class_name]["f1-score"],
            "Support": report[class_name]["support"],
        })


# ==================================================
# 7. SAVE RESULTS
# ==================================================

metrics_df = pd.DataFrame(metrics_records)

predictions_df.to_csv(
    PREDICTIONS_PATH,
    index=False,
)

metrics_df.to_csv(
    METRICS_PATH,
    index=False,
)

print("\n" + "=" * 75)
print("CLASS EVALUATION COMPLETED")
print("=" * 75)

print(f"Total prediction records: {len(predictions_df)}")
print(f"Predictions saved to: {PREDICTIONS_PATH}")
print(f"Class metrics saved to: {METRICS_PATH}")

