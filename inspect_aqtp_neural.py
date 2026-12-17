import json

import numpy as np
import torch
from torch import nn

MODEL_PATH = "models/aqtp_neural.pt"
INPUT_PATH = "results/agentic_eval_inputs_v3_large.jsonl"
RESULT_PATH = "results/agentic_eval_results_v3_large.jsonl"

PLACEMENTS = ("A", "B", "C", "D")

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False,
)

class AQTPNeural(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 4),
        )

    def forward(self, x):
        return self.network(x)

model = AQTPNeural(checkpoint["input_dim"])
model.load_state_dict(checkpoint["state_dict"])
model.eval()

with open(INPUT_PATH) as f:
    observations = {
        row["observation_id"]: row
        for line in f if line.strip()
        for row in [json.loads(line)]
    }

with open(RESULT_PATH) as f:
    results = {
        (row["observation_id"], row["placement"]): row
        for line in f if line.strip()
        for row in [json.loads(line)]
    }

sensor_names = checkpoint["sensor_names"]
mean = np.asarray(checkpoint["scaler_mean"])
scale = np.asarray(checkpoint["scaler_scale"])
mean_latency = checkpoint["mean_train_latency"]

print(
    f"{'ID':>3} {'RF occ':>6} "
    f"{'P(A)':>7} {'P(B)':>7} {'P(C)':>7} {'P(D)':>7} "
    f"{'Neural':>7} {'Correct':>8} {'RF rule':>8}"
)
print("-" * 87)

for obs_id in sorted(checkpoint["test_ids"]):
    obs = observations[obs_id]

    features = np.asarray(
        [obs["sensors"][name] for name in sensor_names]
        + [obs["predicted_occupancy"], obs["rf_confidence"]],
        dtype=np.float32,
    )

    standardized = ((features - mean) / scale).astype(np.float32)

    with torch.no_grad():
        probabilities = torch.sigmoid(
            model(torch.tensor(standardized).unsqueeze(0))
        ).numpy()[0]

    selected_index = min(
        range(4),
        key=lambda j: (
            -float(probabilities[j]),
            mean_latency[PLACEMENTS[j]],
        ),
    )

    selected = PLACEMENTS[selected_index]
    correct = results[(obs_id, selected)]["action_correct"]

    rf_rule = (
        "C" if obs["predicted_occupancy"] == 0 else "A"
    )

    print(
        f"{obs_id:>3} "
        f"{obs['predicted_occupancy']:>6} "
        + " ".join(f"{p:>7.3f}" for p in probabilities)
        + f" {selected:>7} "
        + f"{str(correct):>8} "
        + f"{rf_rule:>8}"
    )
