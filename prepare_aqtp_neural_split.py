import json
from collections import Counter
from pathlib import Path

import numpy as np

INPUT = Path("results/agentic_eval_inputs_v3_large.jsonl")
RESULTS = Path("results/agentic_eval_results_v3_large.jsonl")
OUTPUT = Path("results/aqtp_neural_split.json")

PLACEMENTS = ("A", "B", "C", "D")
SEED = 2027

def read_jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]

observations = read_jsonl(INPUT)
runs = read_jsonl(RESULTS)

ids = [row["observation_id"] for row in observations]
assert len(ids) == len(set(ids)) == 60

counts = Counter(
    (row["observation_id"], row["placement"])
    for row in runs
)
assert len(counts) == 240
assert all(counts[(i, p)] == 1 for i in ids for p in PLACEMENTS)
assert all(row["run_completed"] is True for row in runs)
assert all(isinstance(row["action_correct"], bool) for row in runs)

sensor_keys = set(observations[0]["sensors"])
assert len(sensor_keys) == 16
assert all(set(row["sensors"]) == sensor_keys for row in observations)

rng = np.random.default_rng(SEED)
shuffled = rng.permutation(sorted(ids)).tolist()

split = {
    "seed": SEED,
    "train_ids": shuffled[:40],
    "val_ids": shuffled[40:50],
    "test_ids": shuffled[50:60],
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(split, indent=2) + "\n")

print("Split saved:", OUTPUT)
print("Training observations:", len(split["train_ids"]))
print("Validation observations:", len(split["val_ids"]))
print("Testing observations:", len(split["test_ids"]))
print("Total placement outcomes:", len(runs))
print("Sensor features:", len(sensor_keys))
print("Train IDs:", sorted(split["train_ids"]))
print("Validation IDs:", sorted(split["val_ids"]))
print("Test IDs:", sorted(split["test_ids"]))
