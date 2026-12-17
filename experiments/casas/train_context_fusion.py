import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

BASE = Path("results/casas")

cfg = yaml.safe_load(Path("config/casas/aruba_topology.yaml").read_text())
sensor_room = {
    sensor: room
    for room, sensors in cfg["rooms"].items()
    for sensor in sensors
}
rooms = sorted(cfg["rooms"])

scenarios = {
    r["scenario_id"]: r
    for r in (
        json.loads(line)
        for line in (BASE / "aruba_validation_1000.jsonl").read_text().splitlines()
    )
}

contexts = [
    json.loads(line)
    for line in (BASE / "aruba_context_validation_1000.jsonl").read_text().splitlines()
]
contexts.sort(key=lambda c: scenarios[c["scenario_id"]]["event_index"])

def features(c):
    b = c["behavioral_context"]
    s = c["spatial_context"]
    t = c["temporal_context"]
    current_room = c["observed"]["current_room"]

    behavioral_room = b["candidate_sensors"][0]["room"]
    spatial_room = s["historically_most_likely_next_room"]
    temporal_room = sensor_room.get(t["top_sensor"])

    spatial_probs = s["observed_next_room_probabilities"]

    behavioral_probs = {r: 0.0 for r in rooms}
    for item in b["candidate_sensors"]:
        behavioral_probs[item["room"]] += item["probability"]

    x = []
    x.extend(spatial_probs.get(r, 0.0) for r in rooms)
    x.extend(behavioral_probs[r] for r in rooms)
    x.extend(int(current_room == r) for r in rooms)
    x.extend(int(temporal_room == r) for r in rooms)

    x.extend([
        b["top_probability"],
        b["confidence_margin"],
        b["normalized_entropy"],
        np.log1p(b["training_support"]),
        np.log1p(s["room_transition_support"]),
        t["top_probability"],
        np.log1p(t["training_support"]),
        int(behavioral_room == spatial_room),
        int(temporal_room == spatial_room),
        np.log1p(max(0, c["observed"]["elapsed_seconds"])),
    ])
    return x

X = np.asarray([features(c) for c in contexts], dtype=float)
y = np.asarray([
    sensor_room[scenarios[c["scenario_id"]]["target_sensor"]]
    for c in contexts
])

split = 500

model = RandomForestClassifier(
    n_estimators=150,
    max_depth=8,
    min_samples_leaf=5,
    random_state=2027,
    n_jobs=-1,
)
model.fit(X[:split], y[:split])
predictions = model.predict(X[split:])

spatial_predictions = [
    c["spatial_context"]["historically_most_likely_next_room"]
    for c in contexts[split:]
]
behavioral_predictions = [
    c["behavioral_context"]["candidate_sensors"][0]["room"]
    for c in contexts[split:]
]

print("LOCAL CONTEXT FUSION — CHRONOLOGICAL VALIDATION")
print("=" * 58)
print("Training scenarios:", split)
print("Evaluation scenarios:", len(contexts) - split)
print("Spatial baseline:", f"{accuracy_score(y[split:], spatial_predictions):.1%}")
print("Behavioral baseline:", f"{accuracy_score(y[split:], behavioral_predictions):.1%}")
print("Learned fusion:", f"{accuracy_score(y[split:], predictions):.1%}")
print("Cloud calls: 0")

import joblib

output = BASE / "aruba_context_fusion.joblib"
joblib.dump({
    "model": model,
    "rooms": rooms,
    "feature_count": X.shape[1],
    "training_partition": "first_half_validation",
}, output)

print("Model saved:", output)
