import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "premier_league_advanced_features.csv"

def main():
    print("Loading advanced feature dataset...")

    df = pd.read_csv(DATA_FILE)

    print("\n" + "=" * 55)
    print("1. DATASET STRUCTURE")
    print("=" * 55)

    print(f"Total matches: {len(df)}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Unique fixtures: {df['fixture_id'].nunique()}")

    assert len(df) == 3800, "Unexpected match count." 
    assert df["fixture_id"].nunique() == 3800, "Duplicate fixtures found." 

    print("\nDataset structure passed.")

    print("\n" + "=" * 55)
    print("2. MISSING VALUE CHECK")
    print("=" * 55)

    feature_columns = [
        column for column in df.columns
        if column.startswith(("home_", "away_"))
        and column not in [
            "home_team",
            "away_team",
            "home_goals",
            "away_goals",
        ] 
    ]

    missing = df[feature_columns].isnull().sum()

    print(missing.to_string())

    print(f"\nTotal missing feature values: {missing.sum()}")

    assert missing.sum() == 0, "Missing feature values detected." 

    print("Missing value check passed.")

    print("\n" + "=" * 55)
    print("3. FEATURE VALUE RANGES")
    print("=" * 55)

    print(df[feature_columns].describe().round(3).to_string())

    # Win rates must be between 0 and 1.
    rate_columns = [
        column for column in feature_columns
        if "win_rate" in column
    ]

    for column in rate_columns:
        assert df[column].between(0, 1).all(), (
            f"Invalid win rate in {column}"
        )

    # Historical match counts must be between 0 and 5.
    count_columns = [
        "home_venue_matches_available",
        "away_venue_matches_available",
    ]

    for column in count_columns:
        assert df[column].between(0, 5).all(), (
            f"Invalid match count in {column}"
        )

        assert (df[column] % 1 == 0).all(), (
            f"Non-integer match count in {column}"
        )

    # Rest days cannot be negative.
    rest_columns = [
        "home_rest_days",
        "away_rest_days",
    ]

    for column in rest_columns:
        assert (df[column] >= 0).all(), (
            f"Negative rest days in {column}"
        )

    print("\nFeature range checks passed.")

    print("\n" + "=" * 55)
    print("4. HISTORICAL MATCH AVAILABILITY")
    print("=" * 55)

    for column in count_columns:
        print(f"\n{column}")
        print(df[column].value_counts().sort_index().to_string())

    print("\n" + "=" * 55)
    print("5. SAMPLE AFTER HISTORICAL FORM DEVELOPS")
    print("=" * 55)

    # Display matches after the first 100 records.
    sample_columns = [
        "date",
        "home_team",
        "away_team",
        "home_overall_goals_avg_5",
        "home_venue_goals_avg_5",
        "home_venue_matches_available",
        "away_overall_goals_avg_5",
        "away_venue_goals_avg_5",
        "away_venue_matches_available",
        "home_rest_days",
        "away_rest_days",
    ]

    print(
        df.iloc[100:110][sample_columns].to_string(index=False)
    )

    print("\n" + "=" * 55)
    print("6. FINAL RESULT")
    print("=" * 55)

    print("All advanced feature verification checks passed.")


if __name__ == "__main__":
    main()
 