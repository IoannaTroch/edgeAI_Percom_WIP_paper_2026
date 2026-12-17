import json
from pathlib import Path

import pandas as pd

INPUTS = Path("results/agentic_eval_inputs.jsonl")
RESULTS = Path("results/agentic_eval_results_v3.jsonl")
OUTPUT = Path("results/aqtp_training_data_v3.csv")

def read_jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]

observations = {
    row["observation_id"]: row
    for row in read_jsonl(INPUTS)
}

# Keep one completed result per observation and placement.
completed = {}
for row in read_jsonl(RESULTS):
    if row.get("run_completed"):
        completed[(row["observation_id"], row["placement"])] = row

records = []

for (observation_id, placement), result in completed.items():
    obs = observations[observation_id]
    sensors = obs["sensors"]

    records.append({
        "observation_id": observation_id,
        "placement": placement,
        "rf_confidence": obs["rf_confidence"],
        "predicted_occupancy": obs["predicted_occupancy"],
        "co2": sensors["S5_CO2"],
        "co2_slope": sensors["S5_CO2_Slope"],
        "pir_1": sensors["S6_PIR"],
        "pir_2": sensors["S7_PIR"],
        "sound_1": sensors["S1_Sound"],
        "sound_2": sensors["S2_Sound"],
        "sound_3": sensors["S3_Sound"],
        "sound_4": sensors["S4_Sound"],
        "action_correct": int(result["action_correct"]),
    })

df = pd.DataFrame(records).sort_values(
    ["observation_id", "placement"]
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("AQTP training dataset created.")
print("Rows:", len(df))
print("Unique observations:", df["observation_id"].nunique())
print("\nCorrectness by placement:")
print(df.groupby("placement")["action_correct"].agg(["sum", "count", "mean"]))
