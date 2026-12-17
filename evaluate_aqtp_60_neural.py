import json
from collections import Counter

import numpy as np
import torch
from torch import nn

PLACEMENTS = ("A", "B", "C", "D")
LAMBDA_VALUES = (0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1)

checkpoint = torch.load(
    "models/aqtp_neural.pt",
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

def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

observations = {
    row["observation_id"]: row
    for row in load_jsonl("results/agentic_eval_inputs_v3_large.jsonl")
}

results = {
    (row["observation_id"], row["placement"]): row
    for row in load_jsonl("results/agentic_eval_results_v3_large.jsonl")
}

mean = np.asarray(checkpoint["scaler_mean"])
scale = np.asarray(checkpoint["scaler_scale"])
sensor_names = checkpoint["sensor_names"]
mean_latency = checkpoint["mean_train_latency"]

def probabilities(obs_id):
    obs = observations[obs_id]
    values = np.asarray(
        [obs["sensors"][name] for name in sensor_names]
        + [obs["predicted_occupancy"], obs["rf_confidence"]],
        dtype=np.float32,
    )
    x = ((values - mean) / scale).astype(np.float32)

    with torch.no_grad():
        return torch.sigmoid(
            model(torch.tensor(x).unsqueeze(0))
        ).numpy()[0]

def choose(obs_id, lam):
    probs = probabilities(obs_id)
    scores = [
        float(probs[j]) - lam * mean_latency[p] / 10.0
        for j, p in enumerate(PLACEMENTS)
    ]
    return PLACEMENTS[int(np.argmax(scores))]

def evaluate(ids, lam):
    correct = 0
    latencies = []
    choices = Counter()

    for obs_id in ids:
        placement = choose(obs_id, lam)
        run = results[(obs_id, placement)]
        correct += int(run["action_correct"])
        latencies.append(run["latency_seconds"])
        choices[placement] += 1

    return correct, float(np.mean(latencies)), dict(sorted(choices.items()))


print("ORIGINAL 60-OBSERVATION EVALUATION")
print("Lambda: 0.005")

fresh_ids = sorted(observations.keys())

for label, lam in [
    ("Original AQTP-Neural", 0.0),
    ("Latency-aware AQTP-Neural", 0.005),
]:
    correct, latency, counts = evaluate(fresh_ids, lam)
    print(
        f"{label}: {correct}/{len(fresh_ids)} "
        f"({100 * correct / len(fresh_ids):.1f}%), "
        f"{latency:.2f}s, {counts}"
    )
