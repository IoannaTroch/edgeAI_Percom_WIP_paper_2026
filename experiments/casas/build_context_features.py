import sys
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(".")
config = yaml.safe_load(
    (ROOT / "config/casas/aruba_topology.yaml").read_text()
)

sensor_room = {
    sensor: room
    for room, sensors in config["rooms"].items()
    for sensor in sensors
}

def time_period(hour):
    if 5 <= hour < 11:
        return "morning"
    if 11 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 22:
        return "evening"
    return "night"

# Reconstruct the same consecutive-duplicate-collapsed motion sequence.
events = []
with (ROOT / "data/casas/aruba.txt").open() as f:
    for line in f:
        parts = line.split()
        if (
            len(parts) >= 4
            and parts[2] in sensor_room
            and parts[3] == "ON"
        ):
            sensor = parts[2]
            if not events or events[-1]["sensor"] != sensor:
                events.append({
                    "sensor": sensor,
                    "timestamp": datetime.fromisoformat(
                        parts[0] + "T" + parts[1]
                    ),
                })

train_fraction = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8
cut = int(len(events) * train_fraction)
evaluation_end = (
    int(len(events) * float(sys.argv[4]))
    if len(sys.argv) > 4 else len(events)
)

pair_counts = defaultdict(Counter)
single_counts = defaultdict(Counter)
temporal_counts = defaultdict(Counter)
room_counts = defaultdict(Counter)

# All statistics are fitted strictly on the earlier 80%.
for i in range(2, cut):
    previous = events[i - 2]["sensor"]
    current = events[i - 1]["sensor"]
    target = events[i]["sensor"]
    period = time_period(events[i - 1]["timestamp"].hour)

    pair_counts[(previous, current)][target] += 1
    single_counts[current][target] += 1
    temporal_counts[(current, period)][target] += 1
    room_counts[sensor_room[current]][sensor_room[target]] += 1

def distribution(counts):
    total = sum(counts.values())
    if not total:
        return {}, 0

    return {
        key: count / total
        for key, count in counts.items()
    }, total

def entropy(values):
    return -sum(
        p * math.log2(p)
        for p in values
        if p > 0
    )

def round4(value):
    return round(value, 4)

source = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results/casas/aruba_edge_cloud_pilot.jsonl")
output = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "results/casas/aruba_context_pilot.jsonl")

scenarios = [
    json.loads(line)
    for line in source.read_text().splitlines()
    if line.strip()
]

with output.open("w") as out:
    for scenario in scenarios:
        previous = scenario["previous_sensor"]
        current = scenario["current_sensor"]
        index = scenario["event_index"]

        # Confirm that evaluation timestamps are recovered correctly.
        if not (cut <= index < evaluation_end):
            raise ValueError(
                f"Scenario index outside test partition: {index}"
            )
        if (
            events[index - 2]["sensor"] != previous
            or events[index - 1]["sensor"] != current
        ):
            raise ValueError(
                f"Sequence/index mismatch: {scenario['scenario_id']}"
            )

        timestamp = events[index - 1]["timestamp"]
        period = time_period(timestamp.hour)

        pair = pair_counts[(previous, current)]
        single = single_counts[current]

        # Use pair history when sufficiently supported.
        active = pair if sum(pair.values()) >= 10 else single
        probabilities, support = distribution(active)

        ordered = sorted(
            probabilities.items(),
            key=lambda item: item[1],
            reverse=True
        )

        top_probability = ordered[0][1] if ordered else 0
        second_probability = ordered[1][1] if len(ordered) > 1 else 0

        H = entropy(probabilities.values())
        max_H = math.log2(len(probabilities)) if len(probabilities) > 1 else 0
        normalized_entropy = H / max_H if max_H else 0

        temporal, temporal_support = distribution(
            temporal_counts[(current, period)]
        )

        rooms, room_support = distribution(
            room_counts[sensor_room[current]]
        )

        top_sensor = ordered[0][0] if ordered else None
        top_room = sensor_room[top_sensor] if top_sensor else None

        context = {
            "scenario_id": scenario["scenario_id"],
            "observed": {
                "previous_sensor": previous,
                "current_sensor": current,
                "previous_room": sensor_room[previous],
                "current_room": sensor_room[current],
                "elapsed_seconds": scenario["elapsed_seconds"],
                "time_period": period,
            },
            "behavioral_context": {
                "model": (
                    "two_sensor"
                    if active is pair else "one_sensor"
                ),
                "training_support": support,
                "top_probability": round4(top_probability),
                "confidence_margin": round4(
                    top_probability - second_probability
                ),
                "normalized_entropy": round4(normalized_entropy),
                "candidate_sensors": [
                    {
                        "sensor": sensor,
                        "room": sensor_room[sensor],
                        "probability": round4(probability),
                    }
                    for sensor, probability in ordered[:5]
                ],
            },
            "temporal_context": {
                "period": period,
                "training_support": temporal_support,
                "top_sensor": (
                    max(temporal, key=temporal.get)
                    if temporal else None
                ),
                "top_probability": round4(
                    max(temporal.values(), default=0)
                ),
            },
            "spatial_context": {
                "current_room": sensor_room[current],
                "historically_most_likely_next_room": (
                    max(rooms, key=rooms.get)
                    if rooms else None
                ),
                "room_transition_support": room_support,
                "top_candidate_room": top_room,
                "top_candidate_room_familiarity": round4(
                    rooms.get(top_room, 0)
                ),
                "observed_next_room_probabilities": {
                    room: round4(probability)
                    for room, probability in sorted(
                        rooms.items(),
                        key=lambda item: item[1],
                        reverse=True
                    )[:5]
                },
                "physical_topology_verified": False,
            },
            "metadata": {
                "training_fraction": train_fraction,
                "runtime_ground_truth_used": False,
                "spatial_evidence": "empirical_not_physical",
            },
        }

        out.write(json.dumps(context) + "\n")

print("LOCAL CONTEXT-AWARENESS LAYER")
print("=" * 50)
print("Motion events:", len(events))
print("Training events:", cut)
print("Held-out events:", len(events) - cut)
print("Context records:", len(scenarios))
print("Output:", output)
print()
print("FIRST CONTEXT RECORD")
print(json.dumps(
    json.loads(output.read_text().splitlines()[0]),
    indent=2
))
