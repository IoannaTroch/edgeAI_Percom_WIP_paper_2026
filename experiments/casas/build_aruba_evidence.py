import json
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime

import yaml

cfg = yaml.safe_load(Path("config/casas/aruba_topology.yaml").read_text())
rooms = {s: r for r, ids in cfg["rooms"].items() for s in ids}

events = []
with open("data/casas/aruba.txt") as f:
    for line in f:
        p = line.split()
        if len(p) >= 4 and p[2] in rooms and p[3] == "ON":
            if not events or events[-1][0] != p[2]:
                events.append((p[2], datetime.fromisoformat(p[0] + "T" + p[1])))

cut = int(len(events) * 0.8)

one = defaultdict(Counter)
two = defaultdict(Counter)

for i in range(2, cut):
    previous = events[i - 2][0]
    current = events[i - 1][0]
    target = events[i][0]

    one[current][target] += 1
    two[(previous, current)][target] += 1

source = Path("results/casas/aruba_edge_cloud_pilot.jsonl")
output = Path("results/casas/aruba_evidence_pilot.jsonl")

with source.open() as inp, output.open("w") as out:
    for line in inp:
        scenario = json.loads(line)

        previous = scenario["previous_sensor"]
        current = scenario["current_sensor"]

        pair_counts = two[(previous, current)]
        counts = pair_counts if sum(pair_counts.values()) >= 10 else one[current]

        total = sum(counts.values())
        candidates = [
            {
                "sensor": sensor,
                "room": rooms[sensor],
                "probability": round(count / total, 4),
            }
            for sensor, count in counts.most_common(5)
        ]

        evidence = {
            "scenario_id": scenario["scenario_id"],
            "previous_sensor": previous,
            "current_sensor": current,
            "previous_room": rooms[previous],
            "current_room": rooms[current],
            "elapsed_seconds": scenario["elapsed_seconds"],
            "candidate_next_sensors": candidates,
            "evidence_source": "historical_training_transitions",
        }

        out.write(json.dumps(evidence) + "\n")

print("Created:", output)
print("Scenarios:", sum(1 for _ in output.open()))
print("First evidence record:")
print(json.dumps(json.loads(output.read_text().splitlines()[0]), indent=2))
