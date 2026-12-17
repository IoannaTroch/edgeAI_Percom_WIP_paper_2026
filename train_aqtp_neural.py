import json
import random
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

INPUT = Path("results/agentic_eval_inputs_v3_large.jsonl")
RESULTS = Path("results/agentic_eval_results_v3_large.jsonl")
SPLIT = Path("results/aqtp_neural_split.json")
OUTPUT = Path("models/aqtp_neural.pt")

PLACEMENTS = ("A", "B", "C", "D")
SEED = 2027

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# CPU is sufficient for this small dataset and more reproducible.
device = torch.device("cpu")

def read_jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]

observations = {
    row["observation_id"]: row
    for row in read_jsonl(INPUT)
}
runs = {
    (row["observation_id"], row["placement"]): row
    for row in read_jsonl(RESULTS)
}
split = json.loads(SPLIT.read_text())

sensor_names = sorted(next(iter(observations.values()))["sensors"])
feature_names = sensor_names + ["predicted_occupancy", "rf_confidence"]

def features(obs):
    return [
        float(obs["sensors"][name]) for name in sensor_names
    ] + [
        float(obs["predicted_occupancy"]),
        float(obs["rf_confidence"]),
    ]

def make_data(ids):
    X = np.asarray(
        [features(observations[i]) for i in ids],
        dtype=np.float32,
    )
    Y = np.asarray(
        [
            [
                float(runs[(i, p)]["action_correct"])
                for p in PLACEMENTS
            ]
            for i in ids
        ],
        dtype=np.float32,
    )
    return X, Y

train_ids = split["train_ids"]
val_ids = split["val_ids"]
test_ids = split["test_ids"]

X_train, Y_train = make_data(train_ids)
X_val, Y_val = make_data(val_ids)
X_test, Y_test = make_data(test_ids)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_val = scaler.transform(X_val).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)

Xtr = torch.tensor(X_train, device=device)
Ytr = torch.tensor(Y_train, device=device)
Xva = torch.tensor(X_val, device=device)
Yva = torch.tensor(Y_val, device=device)
Xte = torch.tensor(X_test, device=device)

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

model = AQTPNeural(X_train.shape[1]).to(device)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.01,
)
criterion = nn.BCEWithLogitsLoss()

best_loss = float("inf")
best_state = None
best_epoch = 0
patience = 35
stale = 0

for epoch in range(1, 501):
    model.train()
    optimizer.zero_grad()

    logits = model(Xtr)
    loss = criterion(logits, Ytr)
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        val_loss = criterion(model(Xva), Yva).item()

    if val_loss < best_loss - 1e-5:
        best_loss = val_loss
        best_epoch = epoch
        best_state = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
        }
        stale = 0
    else:
        stale += 1

    if stale >= patience:
        break

model.load_state_dict(best_state)
model.eval()

mean_train_latency = {
    p: float(np.mean([
        runs[(i, p)]["latency_seconds"]
        for i in train_ids
    ]))
    for p in PLACEMENTS
}

def select_neural(obs_id):
    idx = test_ids.index(obs_id)
    with torch.no_grad():
        probabilities = torch.sigmoid(
            model(Xte[idx:idx+1])
        ).cpu().numpy()[0]

    return min(
        range(4),
        key=lambda j: (
            -float(probabilities[j]),
            mean_train_latency[PLACEMENTS[j]],
        )
    )

def evaluate(name, selector):
    choices = Counter()
    correct = 0
    latencies = []

    for obs_id in test_ids:
        placement = selector(obs_id)
        result = runs[(obs_id, placement)]

        choices[placement] += 1
        correct += int(result["action_correct"])
        latencies.append(result["latency_seconds"])

    print(
        f"{name:<22} "
        f"{correct:>2}/{len(test_ids)} "
        f"{correct / len(test_ids):>6.1%} "
        f"{np.mean(latencies):>7.2f}s "
        f"{dict(sorted(choices.items()))}"
    )

print("Device:", device)
print("Train / validation / test:",
      len(train_ids), len(val_ids), len(test_ids))
print("Best epoch:", best_epoch)
print("Best validation loss:", round(best_loss, 4))
print()
print(f"{'Strategy':<22} {'Correct':>5} {'Accuracy':>8} {'Latency':>9} Choices")
print("-" * 78)

evaluate("AQTP-Neural", lambda i: PLACEMENTS[select_neural(i)])
evaluate(
    "RF heuristic",
    lambda i: "C" if observations[i]["predicted_occupancy"] == 0 else "A",
)
evaluate(
    "Greedy confidence",
    lambda i: "A" if observations[i]["rf_confidence"] >= 0.80 else "C",
)
evaluate("All-edge (A)", lambda i: "A")
evaluate("Fixed C", lambda i: "C")
evaluate("All-cloud (D)", lambda i: "D")

oracle = sum(
    any(runs[(i, p)]["action_correct"] for p in PLACEMENTS)
    for i in test_ids
)
print(f"{'Exhaustive oracle':<22} {oracle:>2}/{len(test_ids)} {oracle/len(test_ids):>6.1%}")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
torch.save(
    {
        "state_dict": model.state_dict(),
        "input_dim": X_train.shape[1],
        "sensor_names": sensor_names,
        "feature_names": feature_names,
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "mean_train_latency": mean_train_latency,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "best_epoch": best_epoch,
    },
    OUTPUT,
)

print("\nSaved model:", OUTPUT)
print("Test IDs:", sorted(test_ids))
