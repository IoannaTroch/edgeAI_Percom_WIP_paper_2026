import json
import statistics
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path.cwd()))
from run_hybrid_workflow import call_albert, parse_json_object

BASE = Path("results/casas")
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 3

manifest = [
    json.loads(line)
    for line in (BASE / "aruba_execution_pilot_30.jsonl").read_text().splitlines()
]

contexts = {
    item["scenario_id"]: item
    for item in (
        json.loads(line)
        for line in (BASE / "aruba_context_validation_1000.jsonl").read_text().splitlines()
    )
}

cfg = yaml.safe_load(Path("config/casas/aruba_topology.yaml").read_text())
sensor_room = {
    sensor: room
    for room, ids in cfg["rooms"].items()
    for sensor in ids
}
valid_rooms = sorted(cfg["rooms"])

SYSTEM_PROMPT = (
    "You are a smart-home context reasoning agent. "
    "Predict the ROOM of the next motion detection from the supplied "
    "historical behavioral, temporal, and spatial evidence. "
    "Historical room transitions are not hard physical constraints. "
    "Do not invent events or spatial connections. "
    "Return only JSON with exactly one key: next_room. "
    "next_room must be one of the supplied valid rooms."
)

output = BASE / "aruba_cloud_room_30.jsonl"
completed = set()

if output.exists():
    for line in output.read_text().splitlines():
        if line.strip():
            completed.add(json.loads(line)["scenario_id"])

for scenario in manifest[:LIMIT]:
    sid = scenario["scenario_id"]

    if sid in completed:
        print("Skipping existing:", sid)
        continue

    context = contexts[sid]
    payload = {
        "observed": context["observed"],
        "behavioral_context": context["behavioral_context"],
        "temporal_context": context["temporal_context"],
        "spatial_context": context["spatial_context"],
        "valid_rooms": valid_rooms,
    }

    start = time.perf_counter()
    predicted_room = None
    error = None

    try:
        raw = call_albert(SYSTEM_PROMPT, payload)
        result = parse_json_object(raw)
        predicted_room = result.get("next_room")
        if predicted_room not in valid_rooms:
            raise ValueError(f"Invalid room: {predicted_room}")
    except Exception as exc:
        error = str(exc)

    latency_ms = (time.perf_counter() - start) * 1000
    actual_room = sensor_room[scenario["target_sensor"]]

    record = {
        "scenario_id": sid,
        "method": "ALL_CLOUD",
        "predicted_room": predicted_room,
        "actual_room": actual_room,
        "correct": predicted_room == actual_room,
        "latency_ms": latency_ms,
        "cloud_calls": 1,
        "llm_calls": 1,
        "error": error,
    }

    with output.open("a") as f:
        f.write(json.dumps(record) + "\n")

    print(
        f"{sid}: predicted={predicted_room}, actual={actual_room}, "
        f"correct={record['correct']}, latency={latency_ms:.1f} ms, "
        f"error={error}",
        flush=True,
    )

print("Saved:", output)
