import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

raw = pd.read_csv("datasets/raw/Occupancy_Estimation.csv")
raw["timestamp"] = pd.to_datetime(
    raw["Date"] + " " + raw["Time"],
    format="%Y/%m/%d %H:%M:%S",
)

used = set()
for filename in [
    "results/agentic_eval_inputs.jsonl",
    "results/agentic_eval_inputs_v3_large.jsonl",
]:
    with open(filename) as f:
        used.update(
            pd.Timestamp(json.loads(line)["timestamp"])
            for line in f if line.strip()
        )

raw = raw[raw["timestamp"] > pd.Timestamp("2018-01-10 15:34:59")].copy()

# Exclude previous observations and readings within 2 minutes.
gap = pd.Timedelta(minutes=2)
raw = raw[
    raw["timestamp"].apply(
        lambda t: all(abs(t - u) > gap for u in used)
    )
].copy()

raw["category"] = np.where(
    raw["Room_Occupancy_Count"] == 0,
    "ECO",
    np.where(raw["S5_CO2"] >= 800, "BOOST", "NORMAL"),
)

rng = np.random.default_rng(2028)
selected = []

for category in ["ECO", "NORMAL", "BOOST"]:
    group = raw[raw["category"] == category]
    if len(group) < 10:
        raise RuntimeError(f"Not enough {category} observations")
    indices = rng.choice(group.index.to_numpy(), size=10, replace=False)
    selected.append(group.loc[indices])

sample = pd.concat(selected).sort_values("timestamp").reset_index(drop=True)

sensor_names = [
    c for c in raw.columns
    if c.startswith("S") and c not in {"category"}
]

checkpoint = joblib.load("models/occupancy_rf.joblib")
model = checkpoint["model"]
X = sample[checkpoint["features"]]
pred = model.predict(X)
confidence = model.predict_proba(X).max(axis=1)

output = Path("results/aqtp_fresh_eval_inputs.jsonl")

with output.open("w") as f:
    for i, (_, row) in enumerate(sample.iterrows()):
        record = {
            "observation_id": i,
            "timestamp": str(row["timestamp"]),
            "true_occupancy": int(row["Room_Occupancy_Count"]),
            "predicted_occupancy": int(pred[i]),
            "rf_confidence": float(confidence[i]),
            "sensors": {
                name: float(row[name]) for name in sensor_names
            },
        }
        f.write(json.dumps(record) + "\n")

print("Created:", output)
print("Observations:", len(sample))
print(sample["category"].value_counts().to_string())
