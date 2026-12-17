
import json
from collections import Counter

INPUT_PATH = "results/agentic_eval_inputs_v3_large.jsonl"
RESULT_PATH = "results/agentic_eval_results_v3_large.jsonl"

# Initial greedy confidence threshold.
# This is a predefined experimental setting, not an optimized threshold.
CONFIDENCE_THRESHOLD = 0.80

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

placements = ("A", "B", "C", "D")

expected_pairs = {
    (obs_id, placement)
    for obs_id in observations
    for placement in placements
}
missing = expected_pairs - results.keys()

if missing:
    raise SystemExit(f"Missing {len(missing)} placement results")

def greedy_select(observation):
    """Use edge when RF confidence is high; otherwise cloud reasoning."""
    if observation["rf_confidence"] >= CONFIDENCE_THRESHOLD:
        return "A"
    return "C"

def rf_heuristic_select(observation):
    """Our previously evaluated occupancy-based heuristic."""
    return "C" if observation["predicted_occupancy"] == 0 else "A"

def brute_force_select(obs_id):
    """
    Exhaustively evaluate all four recorded placement outcomes.

    Maximize correctness, then minimize observed latency.
    Uses ground-truth correctness: offline oracle, not online deployment.
    """
    candidates = [
        results[(obs_id, placement)]
        for placement in placements
    ]

    best = max(
        candidates,
        key=lambda row: (
            int(row["run_completed"] and row["action_correct"]),
            -row["latency_seconds"]
        )
    )

    return best["placement"]

strategies = {
    "All-edge": lambda obs_id, obs: "A",
    "All-cloud": lambda obs_id, obs: "D",
    "Best fixed (C)": lambda obs_id, obs: "C",
    "Greedy confidence": lambda obs_id, obs: greedy_select(obs),
    "RF heuristic": lambda obs_id, obs: rf_heuristic_select(obs),
    "Brute-force search": lambda obs_id, obs: brute_force_select(obs_id),
}

print(f"Observations: {len(observations)}")
print(f"Greedy confidence threshold: {CONFIDENCE_THRESHOLD}")
print()
print(
    f"{'Strategy':<23} {'Correct':>9} "
    f"{'Accuracy':>10} {'Mean latency':>14} {'Cloud choices':>14}"
)
print("-" * 76)

for name, select in strategies.items():
    correct = 0
    latencies = []
    choices = Counter()

    for obs_id, obs in sorted(observations.items()):
        placement = select(obs_id, obs)
        result = results[(obs_id, placement)]

        correct += result["action_correct"] is True
        latencies.append(result["latency_seconds"])
        choices[placement] += 1

    accuracy = correct / len(observations)
    mean_latency = sum(latencies) / len(latencies)
    cloud_choices = choices["B"] + choices["C"] + choices["D"]

    print(
        f"{name:<23} {correct:>6}/60 "
        f"{accuracy:>9.1%} {mean_latency:>12.2f}s "
        f"{cloud_choices:>11}/60"
    )

    print("   Placement choices:", dict(sorted(choices.items())))

print()
print("Execution requirements:")
print("Fixed/greedy/RF heuristic: 1 placement execution per observation")
print("Brute force: 4 placement executions per observation")
print()
print("Note: brute-force selection uses recorded ground-truth correctness.")
print("Its displayed latency is the selected execution's latency,")
print("NOT the total cost of evaluating all four placements.")
