
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from aqtp.occupancy_data import load_occupancy_data


MODEL_PATH = Path("models/occupancy_rf.joblib")
RESULTS_PATH = Path("results/occupancy_rf_test.csv")

# Sensor inputs only: never use the ground-truth label.
FEATURES = [
    "S1_Temp", "S2_Temp", "S3_Temp", "S4_Temp",
    "S1_Light", "S2_Light", "S3_Light", "S4_Light",
    "S1_Sound", "S2_Sound", "S3_Sound", "S4_Sound",
    "S5_CO2", "S5_CO2_Slope", "S6_PIR", "S7_PIR",
]


def main():
    df = load_occupancy_data()

    # Explicit chronological ordering.
    df = df.sort_values("timestamp").reset_index(drop=True)

    missing = set(FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"Missing sensor columns: {sorted(missing)}")

    # First 80% for training; last 20% for testing.
    split = int(len(df) * 0.80)

    train = df.iloc[:split].copy()
    test = df.iloc[split:].copy()

    X_train = train[FEATURES]
    y_train = train["Room_Occupancy_Count"].astype(int)

    X_test = test[FEATURES]
    y_test = test["Room_Occupancy_Count"].astype(int)

    print("Training observations:", len(train))
    print("Testing observations:", len(test))
    print("\nTraining class distribution:")
    print(y_train.value_counts().sort_index())
    print("\nTesting class distribution:")
    print(y_test.value_counts().sort_index())

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\nRandom Forest evaluation")
    print("------------------------")
    print("Accuracy:", round(
        accuracy_score(y_test, predictions), 4
    ))
    print("Balanced accuracy:", round(
        balanced_accuracy_score(y_test, predictions), 4
    ))
    print("Macro-F1:", round(
        f1_score(
            y_test,
            predictions,
            average="macro",
            labels=[0, 1, 2, 3],
            zero_division=0,
        ), 4
    ))

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2, 3],
        zero_division=0,
    ))

    print("\nConfusion matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1, 2, 3],
    ))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "train_end": str(train["timestamp"].max()),
        },
        MODEL_PATH,
    )

    test_results = test[
        ["timestamp", "Room_Occupancy_Count"]
    ].copy()

    test_results["prediction"] = predictions

    # Preserve original dataframe indices for future comparison.
    test_results["row_id"] = test.index

    test_results.to_csv(RESULTS_PATH, index=False)

    print("\nModel saved to:", MODEL_PATH)
    print("Test predictions saved to:", RESULTS_PATH)


if __name__ == "__main__":
    main()
