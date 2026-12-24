
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    confusion_matrix,
)

# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

PREDICTIONS_FILE = DATA_DIR / "temporal_class_predictions.csv"
FEATURES_FILE = DATA_DIR / "premier_league_advanced_features.csv"

OUTPUT_FILE = DATA_DIR / "final_model_comparison.csv"

# Class order used throughout our project:
# 0 = Draw, 1 = Home Win, 2 = Away Win

CLASS_NAMES = ["Draw", "Home Win", "Away Win"]
CLASS_CODES = [0, 1, 2]

VALIDATION_SEASONS = [2020, 2021, 2022, 2023, 2024]

CONFIGURATIONS = {
    "RF 1.0": ("Random Forest", 1.0),
    "RF 2.0": ("Random Forest", 2.0),
}


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nLoading prediction and feature datasets...")

predictions_df = pd.read_csv(PREDICTIONS_FILE)
features_df = pd.read_csv(FEATURES_FILE)

required_prediction_columns = [
    "Model",
    "Draw Weight",
    "Season",
    "Fixture ID",
    "Actual Code",
    "Predicted Code",
    "Draw Probability",
    "Home Win Probability",
    "Away Win Probability",
]

missing = [
    col for col in required_prediction_columns
    if col not in predictions_df.columns
]

if missing:
    raise ValueError(
        f"Missing columns in prediction file: {missing}"
    )

if "match_outcome" not in features_df.columns:
    raise ValueError(
        "The advanced feature dataset does not contain "
        "'match_outcome'. Check its target column."
    )


# --------------------------------------------------
# MAP ACTUAL OUTCOMES TO PROJECT CLASS CODES
# --------------------------------------------------

def encode_outcome(value):
    """
    Convert the dataset outcome into:
    Draw = 0, Home Win = 1, Away Win = 2.
    """

    if pd.isna(value):
        raise ValueError("Missing match outcome found.")

    value = str(value).strip().upper()

    mapping = {
        "D": 0,
        "DRAW": 0,
        "0": 0,
        "H": 1,
        "HOME": 1,
        "HOME WIN": 1,
        "1": 1,
        "A": 2,
        "AWAY": 2,
        "AWAY WIN": 2,
        "2": 2,
    }

    if value not in mapping:
        raise ValueError(
            f"Unrecognised outcome value: {value}. "
            "Check the match_outcome encoding."
        )

    return mapping[value]


features_df["Actual Code"] = (
    features_df["match_outcome"].apply(encode_outcome)
)

features_df["season"] = pd.to_numeric(
    features_df["season"],
    errors="raise"
).astype(int)

predictions_df["Season"] = pd.to_numeric(
    predictions_df["Season"],
    errors="raise"
).astype(int)

print(f"Feature rows: {len(features_df)}")
print(f"Prediction rows: {len(predictions_df)}")


# --------------------------------------------------
# VALIDATE THE STORED PREDICTIONS
# --------------------------------------------------

probability_columns = [
    "Draw Probability",
    "Home Win Probability",
    "Away Win Probability",
]

probability_values = predictions_df[probability_columns].to_numpy()

if not np.isfinite(probability_values).all():
    raise ValueError("Non-finite probability values found.")

if (probability_values < 0).any() or (
    probability_values > 1
).any():
    raise ValueError("Probabilities outside the 0-1 range.")

if not np.allclose(
    probability_values.sum(axis=1),
    1.0,
    atol=1e-5
):
    raise ValueError("Some probability rows do not sum to 1.")

# Check that every stored validation outcome matches
# the corresponding outcome in the feature dataset.

actual_lookup = features_df.set_index(
    "fixture_id"
)["Actual Code"]

for _, row in predictions_df.iterrows():
    fixture_id = row["Fixture ID"]

    if fixture_id not in actual_lookup.index:
        raise ValueError(
            f"Fixture {fixture_id} not found in feature dataset."
        )

    if int(row["Actual Code"]) != int(
        actual_lookup.loc[fixture_id]
    ):
        raise ValueError(
            f"Outcome mismatch for fixture {fixture_id}."
        )


# --------------------------------------------------
# METRIC CALCULATION
# --------------------------------------------------

def calculate_metrics(y_true, y_pred, probabilities):
    return {
        "Matches": len(y_true),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "Macro F1": f1_score(
            y_true,
            y_pred,
            labels=CLASS_CODES,
            average="macro",
            zero_division=0,
        ),
        "Log Loss": log_loss(
            y_true,
            probabilities,
            labels=CLASS_CODES,
        ),
        "Brier Score": np.mean(
            np.sum(
                (
                    probabilities
                    - np.eye(3)[np.asarray(y_true)]
                ) ** 2,
                axis=1,
            )
        ),
    }


# --------------------------------------------------
# BUILD COMPARISON DATA
# --------------------------------------------------

results = []

for config_name, (model_name, draw_weight) in CONFIGURATIONS.items():

    print(f"\nEvaluating {config_name}...")

    model_predictions = predictions_df[
        (predictions_df["Model"] == model_name)
        & (
            predictions_df["Draw Weight"].astype(float)
            == draw_weight
        )
    ].copy()

    if len(model_predictions) != 1900:
        raise ValueError(
            f"{config_name}: expected 1900 predictions, "
            f"found {len(model_predictions)}."
        )

    model_predictions = model_predictions.sort_values(
        ["Season", "Fixture ID"]
    )

    y_true = model_predictions["Actual Code"].astype(int).to_numpy()
    y_pred = model_predictions["Predicted Code"].astype(int).to_numpy()
    probabilities = model_predictions[
        probability_columns
    ].to_numpy()

    metrics = calculate_metrics(
        y_true,
        y_pred,
        probabilities,
    )

    results.append({
        "Configuration": config_name,
        **metrics,
    })

    print(f"{config_name} completed.")


# --------------------------------------------------
# BUILD WALK-FORWARD PRIOR BASELINE
# --------------------------------------------------

print("\nBuilding historical-frequency baseline...")

baseline_actual = []
baseline_predictions = []
baseline_probabilities = []

for season in VALIDATION_SEASONS:

    train = features_df[
        features_df["season"] < season
    ]

    validation = features_df[
        features_df["season"] == season
    ].copy()

    if train.empty or validation.empty:
        raise ValueError(
            f"Missing training or validation data for {season}."
        )

    # Class frequencies are calculated using ONLY
    # matches from seasons before the validation season.

    class_counts = (
        train["Actual Code"]
        .value_counts()
        .reindex(CLASS_CODES, fill_value=0)
    )

    class_probabilities = (
        class_counts / class_counts.sum()
    ).to_numpy()

    # Predict the most common historical outcome.
    majority_class = int(
        np.argmax(class_probabilities)
    )

    baseline_actual.extend(
        validation["Actual Code"].astype(int).tolist()
    )

    baseline_predictions.extend(
        [majority_class] * len(validation)
    )

    baseline_probabilities.extend(
        [class_probabilities.tolist()] * len(validation)
    )

baseline_actual = np.asarray(baseline_actual)
baseline_predictions = np.asarray(baseline_predictions)
baseline_probabilities = np.asarray(
    baseline_probabilities
)

baseline_metrics = calculate_metrics(
    baseline_actual,
    baseline_predictions,
    baseline_probabilities,
)

results.append({
    "Configuration": "Historical Prior Baseline",
    **baseline_metrics,
})


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Macro F1",
    ascending=False
)

results_df.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 75)
print("FINAL MODEL COMPARISON")
print("=" * 75)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Balanced Accuracy": "{:.4f}".format,
            "Macro F1": "{:.4f}".format,
            "Log Loss": "{:.4f}".format,
            "Brier Score": "{:.4f}".format,
        }
    )
)

print("\nBaseline class distribution:")
print(
    pd.Series(
        baseline_probabilities[0],
        index=CLASS_NAMES
    ).round(4)
)

print("\nConfusion matrices:")
for config_name, (model_name, draw_weight) in CONFIGURATIONS.items():

    subset = predictions_df[
        (predictions_df["Model"] == model_name)
        & (
            predictions_df["Draw Weight"].astype(float)
            == draw_weight
        )
    ]

    print(f"\n{config_name}")
    print(
        confusion_matrix(
            subset["Actual Code"],
            subset["Predicted Code"],
            labels=CLASS_CODES,
        )
    )

print("\nHistorical Prior Baseline")
print(
    confusion_matrix(
        baseline_actual,
        baseline_predictions,
        labels=CLASS_CODES,
    )
)

print("\nSaved comparison to:")
print(OUTPUT_FILE)
