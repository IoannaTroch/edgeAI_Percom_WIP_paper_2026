
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from aqtp.occupancy_data import load_occupancy_data

from run_hybrid_workflow import (
    MODEL_PATH,
    preprocess,
    estimate_occupancy,
    retrieve_rules,
)

from compare_placements import PLACEMENTS, run_placement

OUTPUT_PATH = Path("results/adaptive_smoke_test.jsonl")



def get_confidence(sensors, bundle):
    model = bundle["model"]
    features = bundle["features"]

    if isinstance(sensors, dict):
        values = [sensors[name] for name in features]
    else:
        values = np.asarray(sensors).reshape(-1).tolist()

    vector = pd.DataFrame([values], columns=features)
    probabilities = model.predict_proba(vector)[0]

    return float(np.max(probabilities))


def choose_placement(confidence):
    """
    Experimental adaptive placement policy.
    Thresholds are not yet validated.
    """
    if confidence >= 0.90:
        return "A", "High RF confidence: both LLM tasks local"

    if confidence >= 0.70:
        return "B", "Medium RF confidence: cloud action selection"

    return "D", "Low RF confidence: both LLM tasks cloud"


def main():
    bundle = joblib.load(MODEL_PATH)
    df = load_occupancy_data()

    split = int(len(df) * 0.80)
    test = df.iloc[split:]

    # Small deterministic smoke test across available classes.
    selected = []

    for occupancy in (0, 2, 3):
        rows = test[
            test["Room_Occupancy_Count"] == occupancy
        ]
        selected.append(rows.iloc[0])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("ADAPTIVE AQTP SMOKE TEST")
    print("========================")

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for row in selected:
            actual = int(row["Room_Occupancy_Count"])

            sensors = preprocess(row, bundle["features"])
            predicted = estimate_occupancy(sensors, bundle)
            rules = retrieve_rules(predicted)

            confidence = get_confidence(sensors, bundle)
            placement, reason = choose_placement(confidence)

            print(f"\nActual occupancy: {actual}")
            print(f"Predicted occupancy: {predicted}")
            print(f"RF confidence: {confidence:.3f}")
            print(f"Selected placement: {placement}")
            print("Reason:", reason)

            result = run_placement(
                placement,
                PLACEMENTS[placement],
                sensors,
                predicted,
                rules,
                actual,
            )

            result["rf_confidence"] = confidence
            result["selection_reason"] = reason
            result["occupancy_correct"] = (
                predicted == actual
            )

            file.write(json.dumps(result) + "\n")
            file.flush()

            print("Execution successful:", result["success"])
            print("Action correct:", result["action_correct"])
            print("Execution time:", result["total_ms"], "ms")

            if result["error"]:
                print("Error:", result["error"])

    print("\nSaved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
