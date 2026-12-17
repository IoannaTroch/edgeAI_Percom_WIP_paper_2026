
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from aqtp.occupancy_data import (
    load_occupancy_data,
    observation_to_prompt,
)

load_dotenv()

API_KEY = os.getenv("ALBERT_API_KEY")
MODEL = os.getenv("ALBERT_MODEL")
API_URL = os.getenv(
    "ALBERT_API_URL",
    "https://albert.api.etalab.gouv.fr/v1/chat/completions",
)

if not API_KEY or not MODEL:
    raise RuntimeError(
        "Set ALBERT_API_KEY and ALBERT_MODEL in .env"
    )

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

RESULTS_PATH = Path("results/albert_evaluation.csv")
RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)


def predict_occupancy(prompt):
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You estimate room occupancy from sensor "
                    "measurements. Return only one integer "
                    "from 0 to 3."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "temperature": 0,
        "max_completion_tokens": 32,
    }

    response = requests.post(
        API_URL,
        headers=HEADERS,
        json=payload,
        timeout=90,
    )
    response.raise_for_status()

    return response.json()["choices"][0]["message"]["content"]


def parse_prediction(text):
    if text is None:
        return None

    match = re.fullmatch(r"\s*([0-3])\s*", text)

    return int(match.group(1)) if match else None


def main():
    df = load_occupancy_data()

    # Balanced pilot: 10 observations from each class.
    sample = (
        df.groupby("Room_Occupancy_Count", group_keys=False)
        .sample(n=10, random_state=42)
        .sort_values("timestamp")
    )

    print(f"Evaluating {len(sample)} observations")
    print(f"Model: {MODEL}")

    existing = pd.DataFrame()
    if RESULTS_PATH.exists():
        existing = pd.read_csv(RESULTS_PATH)

    completed = set()
    if not existing.empty:
        completed = set(existing["row_id"].astype(int))

    for row_id, row in sample.iterrows():
        if row_id in completed:
            print(f"Skipping completed row {row_id}")
            continue

        prompt = observation_to_prompt(row)

        prediction = None
        raw_response = ""
        error = ""

        try:
            raw_response = predict_occupancy(prompt)
            prediction = parse_prediction(raw_response)

        except requests.RequestException as exc:
            error = str(exc)

        result = {
            "row_id": row_id,
            "timestamp": row["timestamp"],
            "ground_truth": int(row["Room_Occupancy_Count"]),
            "prediction": prediction,
            "raw_response": raw_response,
            "error": error,
            "model": MODEL,
        }

        pd.DataFrame([result]).to_csv(
            RESULTS_PATH,
            mode="a",
            header=not RESULTS_PATH.exists(),
            index=False,
        )

        print(
            f"Row {row_id}: "
            f"true={result['ground_truth']}, "
            f"predicted={prediction}"
        )

        time.sleep(0.5)

    results = pd.read_csv(RESULTS_PATH)

    # Evaluate only valid predictions for the current model.
    results = results[results["model"] == MODEL].copy()
    valid = results[results["prediction"].isin([0, 1, 2, 3])]

    if valid.empty:
        print("No valid predictions available.")
        return

    y_true = valid["ground_truth"].astype(int)
    y_pred = valid["prediction"].astype(int)

    print("\nEvaluation results")
    print("------------------")
    print("Valid predictions:", len(valid))
    print("Accuracy:", round(accuracy_score(y_true, y_pred), 4))
    print("Macro-F1:", round(f1_score(y_true, y_pred, average="macro",
                                      labels=[0, 1, 2, 3],
                                      zero_division=0), 4))

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2, 3],
            zero_division=0,
        )
    )

    print("\nConfusion matrix:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]))

    print(f"\nResults saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
