import json
import sys
import time
from pathlib import Path

import yaml
from langgraph.graph import START, END, StateGraph
from typing import TypedDict

sys.path.insert(0, str(Path.cwd()))

from agentic_workflow_v3 import call_llm, parse_json_object

PLACEMENTS = {
    "A": ("edge", "edge"),
    "B": ("edge", "cloud"),
    "C": ("cloud", "edge"),
    "D": ("cloud", "cloud"),
}

cfg = yaml.safe_load(Path("config/casas/aruba_topology.yaml").read_text())
sensor_rooms = {
    sensor: room
    for room, sensors in cfg["rooms"].items()
    for sensor in sensors
}

class State(TypedDict):
    scenario: dict
    evidence: dict
    reasoning_location: str
    decision_location: str
    reasoning: dict
    decision: dict
    verified: bool
    verification_notes: list
    timings: dict

def reasoning_node(state):
    prompt = (
        "You are a smart-home movement reasoning agent. "
        "Analyze the observed motion history and training-derived candidate probabilities. "
        "Do not invent events, physical connections, or evidence. "
        "The room graph is provisional, so do not claim a transition is physically impossible. "
        "Return JSON with exactly: likely_sensor, explanation, uncertainty. "
        "likely_sensor must be a valid sensor ID. "
        "explanation and uncertainty must be short strings."
    )

    start = time.perf_counter()
    raw = call_llm(state["reasoning_location"], prompt, state["evidence"])
    duration = time.perf_counter() - start

    result = parse_json_object(raw)
    if set(result) != {"likely_sensor", "explanation", "uncertainty"}:
        raise ValueError(f"Invalid reasoning fields: {result}")
    if result["likely_sensor"] not in sensor_rooms:
        raise ValueError("Reasoning returned invalid sensor")

    return {
        "reasoning": result,
        "timings": {**state["timings"], "reasoning_s": duration},
    }

def decision_node(state):
    prompt = (
        "You are a smart-home movement decision agent. "
        "Review the reasoning assessment and the independently retrieved evidence. "
        "Select the most defensible next sensor. "
        "Do not automatically copy the reasoning result; check it against the evidence. "
        "Return JSON with exactly: next_sensor, justification. "
        "next_sensor must be a valid motion sensor ID. "
        "justification must be a short string."
    )

    payload = {
        "evidence": state["evidence"],
        "reasoning_assessment": state["reasoning"],
    }

    start = time.perf_counter()
    raw = call_llm(state["decision_location"], prompt, payload)
    duration = time.perf_counter() - start

    result = parse_json_object(raw)
    if set(result) != {"next_sensor", "justification"}:
        raise ValueError(f"Invalid decision fields: {result}")
    if result["next_sensor"] not in sensor_rooms:
        raise ValueError("Decision returned invalid sensor")

    return {
        "decision": result,
        "timings": {**state["timings"], "decision_s": duration},
    }

def verification_node(state):
    start_time = time.perf_counter()
    prediction = state["decision"]["next_sensor"]
    candidates = {
        item["sensor"]
        for item in state["evidence"]["candidate_next_sensors"]
    }

    # Evidence support is a diagnostic, not proof of correctness.
    notes = []
    if prediction not in candidates:
        notes.append("Prediction is outside the top-5 historical candidates")
    if prediction != state["reasoning"]["likely_sensor"]:
        notes.append("Decision differs from reasoning recommendation")

    duration = time.perf_counter() - start_time
    return {
        "verified": prediction in sensor_rooms,
        "verification_notes": notes,
        "timings": {
            **state["timings"],
            "verification_s": duration,
        },
    }

builder = StateGraph(State)
builder.add_node("reasoning", reasoning_node)
builder.add_node("decision", decision_node)
builder.add_node("verification", verification_node)

builder.add_edge(START, "reasoning")
builder.add_edge("reasoning", "decision")
builder.add_edge("decision", "verification")
builder.add_edge("verification", END)

graph = builder.compile()

placement = sys.argv[1] if len(sys.argv) > 1 else "A"
if placement not in PLACEMENTS:
    raise ValueError("Placement must be A, B, C, or D")

scenarios = [
    json.loads(line)
    for line in Path("results/casas/aruba_edge_cloud_pilot.jsonl").read_text().splitlines()
]
evidence_records = {
    r["scenario_id"]: r
    for r in (
        json.loads(line)
        for line in Path("results/casas/aruba_evidence_pilot.jsonl").read_text().splitlines()
    )
}

scenario_number = int(sys.argv[2]) if len(sys.argv) > 2 else 1
if not 1 <= scenario_number <= len(scenarios):
    raise ValueError(f"Scenario number must be between 1 and {len(scenarios)}")
scenario = scenarios[scenario_number - 1]
evidence = evidence_records[scenario["scenario_id"]]
reasoning_location, decision_location = PLACEMENTS[placement]

initial = {
    "scenario": scenario,
    "evidence": evidence,
    "reasoning_location": reasoning_location,
    "decision_location": decision_location,
    "reasoning": {},
    "decision": {},
    "verified": False,
    "verification_notes": [],
    "timings": {},
}

start = time.perf_counter()
result = graph.invoke(initial)
total_latency = time.perf_counter() - start

prediction = result["decision"]["next_sensor"]

print("\nARUBA AGENTIC WORKFLOW")
print("Scenario:", scenario["scenario_id"])
print("Placement:", placement)
print("Reasoning:", json.dumps(result["reasoning"]))
print("Decision:", json.dumps(result["decision"]))
print("Verified:", result["verified"])
print("Verification notes:", result["verification_notes"])
print("Predicted sensor:", prediction)
print("Actual sensor:", scenario["target_sensor"])
print("Correct:", prediction == scenario["target_sensor"])
print("Stage latencies:", result["timings"])
print("End-to-end latency (s):", round(total_latency, 3))


# Persist one result per scenario and placement.
output = Path("results/casas/aruba_agentic_results.jsonl")
output.parent.mkdir(parents=True, exist_ok=True)

record = {
    "scenario_id": scenario["scenario_id"],
    "event_index": scenario["event_index"],
    "placement": placement,
    "reasoning_location": reasoning_location,
    "decision_location": decision_location,
    "reasoning": result["reasoning"],
    "decision": result["decision"],
    "prediction": prediction,
    "target": scenario["target_sensor"],
    "correct": prediction == scenario["target_sensor"],
    "transition_type": scenario["transition_type"],
    "verified": result["verified"],
    "verification_notes": result["verification_notes"],
    "reasoning_s": result["timings"]["reasoning_s"],
    "decision_s": result["timings"]["decision_s"],
    "end_to_end_s": total_latency,
    "cloud_calls": int(reasoning_location == "cloud")
                   + int(decision_location == "cloud"),
}

with output.open("a") as f:
    f.write(json.dumps(record) + "\\n")

print("Result saved:", output)
