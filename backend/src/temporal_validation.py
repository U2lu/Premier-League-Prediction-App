
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

from xgboost import XGBClassifier


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

DATA_PATH = DATA_DIR / "premier_league_advanced_features.csv"

RANDOM_STATE = 42
MAX_REST_DAYS = 30

LABEL_MAP = {
    "D": 0,
    "H": 1,
    "A": 2,
}

LABEL_NAMES = ["Draw", "Home Win", "Away Win"]

# Each validation season is trained only on earlier seasons.
VALIDATION_SEASONS = [2020, 2021, 2022, 2023, 2024]

# Values above 1 increase the importance of draws.
DRAW_WEIGHTS = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]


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
    inplace=True,
)

df.reset_index(drop=True, inplace=True)

df["target"] = df["match_outcome"].map(LABEL_MAP)

if df["target"].isna().any():
    raise ValueError("Unexpected match outcome found.")

missing_features = [
    feature for feature in FEATURES
    if feature not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing features: {missing_features}"
    )

if df[FEATURES].isna().any().any():
    raise ValueError("Missing feature values detected.")

# Apply the same rest-day cap used in the previous experiment.
df["home_rest_days"] = df["home_rest_days"].clip(
    upper=MAX_REST_DAYS
)

df["away_rest_days"] = df["away_rest_days"].clip(
    upper=MAX_REST_DAYS
)

available_seasons = sorted(df["season"].unique())

print(f"Total matches: {len(df)}")
print(f"Available seasons: {available_seasons}")

for season in VALIDATION_SEASONS:
    if season not in available_seasons:
        raise ValueError(
            f"Validation season {season} is missing."
        )

    if not (df["season"] < season).any():
        raise ValueError(
            f"No training data available before season {season}."
        )


# ==================================================
# 4. MODEL FACTORIES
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
# 5. METRICS
# ==================================================

def calculate_metrics(y_true, predictions, probabilities):

    return {
        "Accuracy": accuracy_score(
            y_true, predictions
        ),

        "Balanced Accuracy": balanced_accuracy_score(
            y_true, predictions
        ),

        "Macro F1": f1_score(
            y_true,
            predictions,
            average="macro",
        ),

        "Log Loss": log_loss(
            y_true,
            probabilities,
            labels=[0, 1, 2],
        ),

        "Draw Precision": precision_score(
            y_true,
            predictions,
            labels=[0],
            average=None,
            zero_division=0,
        )[0],

        "Draw Recall": recall_score(
            y_true,
            predictions,
            labels=[0],
            average=None,
            zero_division=0,
        )[0],
    }


# ==================================================
# 6. EXPERIMENT STORAGE
# ==================================================

# Stores predictions from every validation fold.
# This allows us to calculate pooled metrics across seasons.

prediction_store = {}

season_results = []

total_experiments = (
    len(VALIDATION_SEASONS)
    * len(DRAW_WEIGHTS)
    * 2
)

completed_experiments = 0


# ==================================================
# 7. WALK-FORWARD VALIDATION
# ==================================================

for validation_season in VALIDATION_SEASONS:

    print("\n" + "=" * 75)
    print(
        f"VALIDATION SEASON: "
        f"{validation_season}/{validation_season + 1}"
    )
    print("=" * 75)

    # Only use seasons before the validation season.
    train_df = df[
        df["season"] < validation_season
    ].copy()

    validation_df = df[
        df["season"] == validation_season
    ].copy()

    X_train = train_df[FEATURES]
    y_train = train_df["target"]

    X_val = validation_df[FEATURES]
    y_val = validation_df["target"]

    print(f"Training matches: {len(train_df)}")
    print(f"Validation matches: {len(validation_df)}")

    print("Training seasons:", sorted(train_df["season"].unique()))

    if len(validation_df) == 0:
        raise ValueError("Validation dataset is empty.")

    # Each model and weight combination gets its own fit.
    for draw_weight in DRAW_WEIGHTS:

        for model_type in ["Random Forest", "XGBoost"]:

            completed_experiments += 1

            print(
                f"\n[{completed_experiments}/{total_experiments}] "
                f"{model_type} | Draw weight: {draw_weight}"
            )

            # -------------------------------
            # RANDOM FOREST
            # -------------------------------

            if model_type == "Random Forest":

                model = create_random_forest(
                    draw_weight
                )

                model.fit(X_train, y_train)

            # -------------------------------
            # XGBOOST
            # -------------------------------

            else:

                model = create_xgboost()

                # Apply extra weight only to draw examples.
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

           
            # -------------------------------
            # PREDICTIONS
            # -------------------------------

            predictions = model.predict(X_val)

            # Generate probabilities as float64 for reliable metric calculations.
            probabilities = np.asarray(
                model.predict_proba(X_val),
                dtype=np.float64
            )

            # Ensure probability columns match our label order:
            # 0 = Draw, 1 = Home Win, 2 = Away Win
            expected_classes = np.array([0, 1, 2])
            model_classes = np.asarray(model.classes_)

            if not np.array_equal(model_classes, expected_classes):
                column_order = [
                    list(model_classes).index(label)
                    for label in expected_classes
                ]
                probabilities = probabilities[:, column_order]

            # Validate probability output.
            if probabilities.shape[1] != 3:
                raise ValueError(
                    f"Expected 3 probability columns, got {probabilities.shape[1]}"
                )

            if not np.isfinite(probabilities).all():
                raise ValueError("Non-finite probability values detected.")

            if (probabilities < 0).any():
                raise ValueError("Negative probability values detected.")

            # Normalize each row to ensure probabilities sum to exactly 1.
            row_sums = probabilities.sum(axis=1, keepdims=True)

            if (row_sums <= 0).any():
                raise ValueError("Invalid probability row detected.")

            probabilities = probabilities / row_sums


            # -------------------------------
            # STORE PREDICTIONS FOR POOLED RESULTS
            # -------------------------------

            key = (model_type, draw_weight)

            if key not in prediction_store:
                prediction_store[key] = {
                    "actual": [],
                    "predictions": [],
                    "probabilities": [],
                }

            prediction_store[key]["actual"].extend(y_val.tolist())

            prediction_store[key]["predictions"].extend(
                predictions.tolist()
            )

            prediction_store[key]["probabilities"].extend(
                probabilities.tolist()
            )



            # -------------------------------
            # SEASON METRICS
            # -------------------------------

            metrics = calculate_metrics(
                y_val,
                predictions,
                probabilities,
            )

            season_result = {
                "Model": model_type,
                "Draw Weight": draw_weight,
                "Season": validation_season,
                "Training Matches": len(train_df),
                "Validation Matches": len(validation_df),
                **metrics,
            }

            season_results.append(season_result)

            print(
                f"Accuracy: {metrics['Accuracy']:.4f} | "
                f"Macro F1: {metrics['Macro F1']:.4f} | "
                f"Draw Recall: {metrics['Draw Recall']:.4f} | "
                f"Log Loss: {metrics['Log Loss']:.4f}"
            )


# ==================================================
# 8. POOLED VALIDATION RESULTS
# ==================================================

print("\n\n" + "=" * 95)
print("POOLED WALK-FORWARD VALIDATION RESULTS")
print("=" * 95)

pooled_results = []

for (model_type, draw_weight), stored in prediction_store.items():

    y_true = np.array(stored["actual"])
    predictions = np.array(stored["predictions"])
    probabilities = np.array(stored["probabilities"])

    metrics = calculate_metrics(
        y_true,
        predictions,
        probabilities,
    )

    pooled_results.append({
        "Model": model_type,
        "Draw Weight": draw_weight,
        "Validation Matches": len(y_true),
        **metrics,
    })

pooled_df = pd.DataFrame(pooled_results)

print("\nDEBUG INFORMATION")
print("Prediction store entries:", len(prediction_store))
print("Pooled results entries:", len(pooled_results))
print("Pooled DataFrame columns:", pooled_df.columns.tolist())

if pooled_df.empty:
    raise ValueError(
        "No pooled results were generated. "
        "Check whether the validation and model-training loops executed."
    )

pooled_df.sort_values(
    ["Macro F1", "Log Loss"],
    ascending=[False, True],
    inplace=True,
)

print(
    pooled_df.round(4).to_string(index=False)
)


# ==================================================
# 9. SEASON-BY-SEASON RESULTS
# ==================================================

season_df = pd.DataFrame(season_results)

print("\n\n" + "=" * 95)
print("SEASON-BY-SEASON RESULTS")
print("=" * 95)

for season in VALIDATION_SEASONS:

    print(f"\nSEASON: {season}/{season + 1}")

    season_subset = season_df[
        season_df["Season"] == season
    ]

    print(
        season_subset[
            [
                "Model",
                "Draw Weight",
                "Accuracy",
                "Balanced Accuracy",
                "Macro F1",
                "Log Loss",
                "Draw Precision",
                "Draw Recall",
            ]
        ].round(4).to_string(index=False)
    )


# ==================================================
# 10. SAVE RESULTS
# ==================================================

pooled_path = (
    DATA_DIR / "temporal_validation_summary.csv"
)

season_path = (
    DATA_DIR / "temporal_validation_by_season.csv"
)

pooled_df.to_csv(
    pooled_path,
    index=False,
)

season_df.to_csv(
    season_path,
    index=False,
)

print("\n" + "=" * 75)
print("EXPERIMENT COMPLETED")
print("=" * 75)

print(f"Pooled results saved to: {pooled_path}")
print(f"Season results saved to: {season_path}")
