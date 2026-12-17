import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from aqtp.occupancy_data import load_occupancy_data
from aqtp.action_policy import expected_action
from run_hybrid_workflow import MODEL_PATH

OUTPUT = Path("results/agentic_eval_inputs_v3_large.jsonl")
PILOT = Path("results/agentic_eval_inputs.jsonl")

PER_ACTION = 20
RANDOM_SEED = 2027

df = load_occupancy_data()
bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
features = bundle["features"]
train_end = pd.to_datetime(bundle["train_end"])

# Only observations after the occupancy model's training cutoff.
test_df = df.loc[
    pd.to_datetime(df["timestamp"]) > train_end
].copy()

# Exclude observations already used in the pilot.
pilot_timestamps = set()

with PILOT.open() as f:
    for line in f:
        if line.strip():
            pilot_timestamps.add(
                pd.Timestamp(json.loads(line)["timestamp"])
            )

test_df = test_df.loc[
    ~pd.to_datetime(test_df["timestamp"]).isin(pilot_timestamps)
].copy()

# Determine the ground-truth final action category.
def action_category(row):
    action = expected_action(
        int(row["Room_Occupancy_Count"]),
        float(row["S5_CO2"]),
    )
    return action["ventilation"]

test_df["action_category"] = test_df.apply(
    action_category, axis=1
)

print("Available held-out observations by action:")
print(test_df["action_category"].value_counts().sort_index())

rng = np.random.default_rng(RANDOM_SEED)
selected_indices = []

for category in ("eco", "normal", "boost"):
    candidates = test_df.loc[
        test_df["action_category"] == category
    ]

    if len(candidates) < PER_ACTION:
        raise ValueError(
            f"Not enough {category} observations: "
            f"need {PER_ACTION}, found {len(candidates)}"
        )

    chosen = rng.choice(
        candidates.index.to_numpy(),
        size=PER_ACTION,
        replace=False,
    )
    selected_indices.extend(chosen.tolist())

sample = test_df.loc[selected_indices].copy()
sample = sample.sort_values("timestamp").reset_index(drop=True)

predictions = model.predict(sample[features])
probabilities = model.predict_proba(sample[features])

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

if OUTPUT.exists():
    raise SystemExit(
        f"{OUTPUT} already exists. Refusing to overwrite it."
    )

with OUTPUT.open("w") as f:
    for i, (_, row) in enumerate(sample.iterrows()):
        record = {
            "observation_id": i,
            "timestamp": str(row["timestamp"]),
            "true_occupancy": int(row["Room_Occupancy_Count"]),
            "predicted_occupancy": int(predictions[i]),
            "rf_confidence": float(probabilities[i].max()),
            "sensors": {
                feature: float(row[feature])
                for feature in features
            },
        }
        f.write(json.dumps(record) + "\n")

print("\nSaved:", OUTPUT)
print("Total observations:", len(sample))
print("Final action distribution:")
print(sample["action_category"].value_counts().sort_index())
print(
    "RF occupancy accuracy:",
    round(
        float(
            np.mean(
                predictions
                == sample["Room_Occupancy_Count"].to_numpy()
            )
        ),
        3,
    ),
)
print(
    "Overlap with pilot:",
    sum(
        pd.to_datetime(sample["timestamp"]).isin(pilot_timestamps)
    ),
)
