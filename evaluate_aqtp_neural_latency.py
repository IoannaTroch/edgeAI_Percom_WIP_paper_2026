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

val_ids = checkpoint["val_ids"]
test_ids = checkpoint["test_ids"]

print("VALIDATION RESULTS")
print(f"{'Lambda':>8} {'Correct':>9} {'Mean latency':>14} Choices")
print("-" * 72)

validation_scores = []

for lam in LAMBDA_VALUES:
    correct, latency, choices = evaluate(val_ids, lam)
    validation_scores.append((correct, -latency, -lam, lam))
    print(
        f"{lam:>8.3f} {correct:>6}/{len(val_ids)} "
        f"{latency:>12.2f}s {choices}"
    )

# Maximize validation accuracy first, then minimize observed
# validation latency. Prefer smaller lambda if still tied.
best_lambda = max(validation_scores)[3]

print()
print("Selected lambda from validation:", best_lambda)
print()
print("DEVELOPMENT TEST RESULTS")
print(f"{'Strategy':<25} {'Correct':>9} {'Mean latency':>14} Choices")
print("-" * 78)

for name, lam in (
    ("Original AQTP-Neural", 0.0),
    ("Latency-aware AQTP-Neural", best_lambda),
):
    correct, latency, choices = evaluate(test_ids, lam)
    print(
        f"{name:<25} {correct:>6}/{len(test_ids)} "
        f"{latency:>12.2f}s {choices}"
    )

print()
print("Note: lambda was selected on validation data.")
print("The test set has already been inspected, so these are")
print("exploratory development results, not independent confirmation.")
