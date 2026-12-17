import json
import sys
from collections import Counter
from pathlib import Path

import yaml

BASE = Path("results/casas")

policy_data = json.loads(
    (BASE / "aruba_local_policy.json").read_text()
)
policy = policy_data["policy"]

cfg = yaml.safe_load(
    Path("config/casas/aruba_topology.yaml").read_text()
)
sensor_room = {
    sensor: room
    for room, sensors in cfg["rooms"].items()
    for sensor in sensors
}

def route(context):
    behavioral = context["behavioral_context"]
    spatial = context["spatial_context"]
    temporal = context["temporal_context"]

    predicted_room = spatial[
        "historically_most_likely_next_room"
    ]

    room_confidence = spatial[
        "observed_next_room_probabilities"
    ].get(predicted_room, 0.0)

    behavioral_room = behavioral[
        "candidate_sensors"
    ][0]["room"]

    temporal_sensor = temporal["top_sensor"]
    temporal_room = (
        sensor_room.get(temporal_sensor)
        if temporal_sensor else None
    )

    behavioral_agreement = behavioral_room == predicted_room
    temporal_agreement = temporal_room == predicted_room

    eligible = (
        room_confidence >= policy["confidence_threshold"]
        and spatial["room_transition_support"]
            >= policy["minimum_support"]
        and (
            not policy["require_behavioral_agreement"]
            or behavioral_agreement
        )
        and (
            not policy["require_temporal_agreement"]
            or temporal_agreement
        )
    )

    if eligible:
        execution = "LOCAL_FAST_PATH"
        reason = "Context models agree and reliability criteria pass"
    else:
        execution = "EDGE_REVIEW"
        reason = "Additional contextual reasoning required"

    return {
        "scenario_id": context["scenario_id"],
        "execution": execution,
        "task": "next_room",
        "predicted_room": (
            predicted_room if eligible else None
        ),
        "candidate_room": predicted_room,
        "room_confidence": room_confidence,
        "behavioral_agreement": behavioral_agreement,
        "temporal_agreement": temporal_agreement,
        "reason": reason,
        "cloud_calls": 0,
        "llm_calls": 0,
        "ground_truth_accessed": False,
    }

def main():
    input_file = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else BASE / "aruba_context_validation_1000.jsonl"
    )

    output_file = Path(
        sys.argv[2]
        if len(sys.argv) > 2
        else BASE / "aruba_router_validation.jsonl"
    )

    counts = Counter()

    with input_file.open() as source, output_file.open("w") as out:
        for line in source:
            if not line.strip():
                continue

            context = json.loads(line)
            decision = route(context)

            counts[decision["execution"]] += 1
            out.write(json.dumps(decision) + "\n")

    total = sum(counts.values())

    print("CONTEXT-AWARE EDGE-FIRST CONTROLLER")
    print("=" * 55)
    print("Total contexts:", total)

    for execution in ("LOCAL_FAST_PATH", "EDGE_REVIEW"):
        n = counts[execution]
        print(
            f"{execution}: {n}/{total} "
            f"({n / total:.1%})"
            if total else f"{execution}: 0"
        )

    print("Cloud calls:", 0)
    print("LLM calls:", 0)
    print("Saved routing decisions:", output_file)
    print()
    print("First decision:")
    if total:
        print(json.dumps(
            json.loads(output_file.read_text().splitlines()[0]),
            indent=2
        ))

if __name__ == "__main__":
    main()
