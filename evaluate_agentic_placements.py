import argparse
import json
import time
from pathlib import Path

from agentic_workflow_real_data import graph

INPUT = Path("results/agentic_eval_inputs.jsonl")
OUTPUT = Path("results/agentic_eval_results.jsonl")

PLACEMENTS = {
    "A": ("edge", "edge"),
    "B": ("edge", "cloud"),
    "C": ("cloud", "edge"),
    "D": ("cloud", "cloud"),
}


def expected_action(occupancy):
    occupied = occupancy > 0
    return {
        "lighting": "on" if occupied else "off",
        "ventilation": "normal" if occupied else "eco",
    }


def load_jsonl(path):
    if not path.exists():
        return []

    with path.open() as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Number of observations to evaluate",
    )
    args = parser.parse_args()

    observations = load_jsonl(INPUT)[:args.limit]
    previous = load_jsonl(OUTPUT)

    completed = {
        (r["observation_id"], r["placement"])
        for r in previous
        if r.get("run_completed", False)
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    for observation in observations:
        for name, (reasoning_location, action_location) in PLACEMENTS.items():
            key = (observation["observation_id"], name)

            if key in completed:
                print(f"SKIP {key}: already completed")
                continue

            print(
                f"\nRUN observation={observation['observation_id']} "
                f"placement={name}"
            )

            state = {
                "occupancy": observation["predicted_occupancy"],
                "confidence": observation["rf_confidence"],
                "sensors": observation["sensors"],
                "sensor_evidence": {},
                "evidence_checked": False,
                "reasoning_location": reasoning_location,
                "action_location": action_location,
                "reasoning": {},
                "reasoning_valid": False,
                "action": {},
                "valid": False,
                "revisions": 0,
                "trace": [],
            }

            start = time.perf_counter()

            try:
                result = graph.invoke(state)
                elapsed = time.perf_counter() - start

                action = result["action"]

                record = {
                    "observation_id": observation["observation_id"],
                    "placement": name,
                    "reasoning_location": reasoning_location,
                    "action_location": action_location,
                    "true_occupancy": observation["true_occupancy"],
                    "predicted_occupancy": observation["predicted_occupancy"],
                    "rf_confidence": observation["rf_confidence"],
                    "action": action,
                    "action_correct": (
                        action == expected_action(
                            observation["true_occupancy"]
                        )
                    ),
                    "policy_valid": bool(result["valid"]),
                    "revisions": int(result["revisions"]),
                    "latency_seconds": round(elapsed, 3),
                    "run_completed": True,
                    "trace": result["trace"],
                }

            except Exception as error:
                elapsed = time.perf_counter() - start

                record = {
                    "observation_id": observation["observation_id"],
                    "placement": name,
                    "run_completed": False,
                    "latency_seconds": round(elapsed, 3),
                    "error": f"{type(error).__name__}: {error}",
                }

            with OUTPUT.open("a") as f:
                f.write(json.dumps(record) + "\n")

            print(
                "Completed:", record["run_completed"],
                "| Correct:", record.get("action_correct"),
                "| Policy valid:", record.get("policy_valid"),
                "| Latency:", record["latency_seconds"], "s",
            )

    print("\nResults saved to:", OUTPUT)


if __name__ == "__main__":
    main()