import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from aqtp.occupancy_data import load_occupancy_data
from run_hybrid_workflow import MODEL_PATH

OUTPUT = Path("results/agentic_eval_inputs.jsonl")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

df = load_occupancy_data()
bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
features = bundle["features"]
train_end = pd.to_datetime(bundle["train_end"])

test_df = df.loc[
    pd.to_datetime(df["timestamp"]) > train_end
].copy()

# Deterministic, class-stratified pilot sample.
rng = np.random.default_rng(42)
selected_indices = []

for occupancy_class in sorted(
    test_df["Room_Occupancy_Count"].unique()
):
    class_indices = test_df.index[
        test_df["Room_Occupancy_Count"] == occupancy_class
    ].to_numpy()

    n = min(4, len(class_indices))

    chosen = rng.choice(
        class_indices,
        size=n,
        replace=False,
    )

    selected_indices.extend(chosen.tolist())

sample = test_df.loc[selected_indices].copy()
sample = sample.sort_values("timestamp")

X = sample[features]
predictions = model.predict(X)
probabilities = model.predict_proba(X)

with OUTPUT.open("w") as f:
    for i, (_, row) in enumerate(sample.iterrows()):
        record = {
            "observation_id": i,
            "timestamp": str(row["timestamp"]),
            "true_occupancy": int(
                row["Room_Occupancy_Count"]
            ),
            "predicted_occupancy": int(predictions[i]),
            "rf_confidence": float(
                probabilities[i].max()
            ),
            "sensors": {
                feature: float(row[feature])
                for feature in features
            },
        }

        f.write(json.dumps(record) + "\n")

print("Saved:", OUTPUT)
print("Number of observations:", len(sample))
print(
    "Class distribution:",
    sample["Room_Occupancy_Count"]
    .value_counts()
    .sort_index()
    .to_dict()
)
print(
    "RF prediction accuracy:",
    round(float(np.mean(
        predictions == sample["Room_Occupancy_Count"].to_numpy()
    )), 3)
)