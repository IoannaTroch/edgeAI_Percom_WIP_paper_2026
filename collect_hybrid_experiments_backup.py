
import json
import time
from collections import Counter
from pathlib import Path

import joblib
import pandas as pd

from aqtp.occupancy_data import load_occupancy_data

from run_hybrid_workflow import (
    MODEL_PATH,
    ALBERT_MODEL,
    preprocess,
    estimate_occupancy,
    retrieve_rules,
    reason_about_situation,
    select_action,
    validate_action,
)

OUTPUT_PATH = Path("results/hybrid_experiments.jsonl")

PLACEMENT = {
    "T1": "edge",
    "T2": "edge",
    "T3": "edge",
    "T4": "cloud",
    "T5": "cloud",
    "T6": "edge",
}

# Fixed seed makes the pilot reproducible.
RANDOM_SEED = 42

# The chronological test set has classes 0, 2, 3,
# but no class 1.
SAMPLE_PER_CLASS = {
    0: 14,
    2: 13,
    3: 13,
}


def load_completed_ids():
    completed = set()

    if not OUTPUT_PATH.exists():
        return completed

    with OUTPUT_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            if (
                record.get("model") == ALBERT_MODEL
                and record.get("placement") == PLACEMENT
            ):
                completed.add(record["row_id"])

    return completed


def append_result(record):
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")
        file.flush()


def run_one(row_id, row, bundle):
    actual = int(row["Room_Occupancy_Count"])

    record = {
        "row_id": int(row_id),
        "timestamp": str(row["timestamp"]),
        "model": ALBERT_MODEL,
        "placement": PLACEMENT.copy(),
        "actual_occupancy": actual,
        "predicted_occupancy": None,
        "occupancy_correct": False,
        "policy_compliant": False,
        "action_correct": False,
        "reasoning": None,
        "recommended_action": None,
        "task_durations_ms": {},
        "total_duration_ms": None,
        "success": False,
        "failed_task": None,
        "error": None,
    }

    started = time.perf_counter()
    current_task = None

    def execute(name, function, *args):
        nonlocal current_task

        current_task = name
        task_started = time.perf_counter()

        try:
            return function(*args)
        finally:
            elapsed = (
                time.perf_counter() - task_started
            ) * 1000

            record["task_durations_ms"][name] = round(
                elapsed, 2
            )

    try:
        sensors = execute(
            "T1", preprocess, row, bundle["features"]
        )

        occupancy = execute(
            "T2", estimate_occupancy, sensors, bundle
        )

        record["predicted_occupancy"] = occupancy
        record["occupancy_correct"] = occupancy == actual

        rules = execute(
            "T3", retrieve_rules, occupancy
        )

        reasoning = execute(
            "T4",
            reason_about_situation,
            occupancy,
            sensors,
            rules,
        )

        record["reasoning"] = reasoning

        action = execute(
            "T5",
            select_action,
            occupancy,
            reasoning,
            rules,
        )

        record["recommended_action"] = action

        validation = execute(
            "T6", validate_action, action, rules
        )

        record["policy_compliant"] = bool(
            validation["policy_compliant"]
        )

        # Independent action reference:
        # evaluate against TRUE occupancy, not predicted.
        expected_action = (
            {"lighting": "off", "ventilation": "eco"}
            if actual == 0
            else {"lighting": "on", "ventilation": "normal"}
        )

        record["action_correct"] = (
            action.get("lighting")
            == expected_action["lighting"]
            and action.get("ventilation")
            == expected_action["ventilation"]
        )

        record["success"] = True

    except Exception as exc:
        record["failed_task"] = current_task
        record["error"] = (
            f"{type(exc).__name__}: {str(exc)[:500]}"
        )

    finally:
        record["total_duration_ms"] = round(
            (time.perf_counter() - started) * 1000,
            2,
        )

    return record


def show_summary(sample_ids):
    records = []

    with OUTPUT_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            if (
                record.get("row_id") in sample_ids
                and record.get("model") == ALBERT_MODEL
                and record.get("placement") == PLACEMENT
            ):
                records.append(record)

    # Keep the most recent attempt per observation.
    by_id = {
        record["row_id"]: record
        for record in records
    }

    records = list(by_id.values())

    if not records:
        print("No experiment records available.")
        return

    total = len(records)
    completed = sum(r["success"] for r in records)
    occupancy_correct = sum(
        r["occupancy_correct"] for r in records
    )
    action_correct = sum(
        r["action_correct"] for r in records
    )
    policy_compliant = sum(
        r["policy_compliant"] for r in records
    )

    durations = [
        r["total_duration_ms"]
        for r in records
    ]

    print("\nEXPERIMENT SUMMARY")
    print("------------------")
    print("Model:", ALBERT_MODEL)
    print("Recorded observations:", total)
    print("Successful executions:", completed)
    print("Execution success rate:", round(
        completed / total, 4
    ))
    print("Occupancy accuracy:", round(
        occupancy_correct / total, 4
    ))
    print("Action correctness:", round(
        action_correct / total, 4
    ))
    print("Policy compliance:", round(
        policy_compliant / total, 4
    ))
    print("Mean duration (ms):", round(
        sum(durations) / len(durations), 2
    ))

    print("\nFailures by task:")
    failures = Counter(
        r["failed_task"]
        for r in records
        if not r["success"]
    )
    print(dict(failures))

    print("\nResults:", OUTPUT_PATH)


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Train the occupancy Random Forest first."
        )

    bundle = joblib.load(MODEL_PATH)
    df = load_occupancy_data()

    # Use exactly the chronological split used in training.
    split = int(len(df) * 0.80)
    test = df.iloc[split:].copy()

    selected = []

    for occupancy, count in SAMPLE_PER_CLASS.items():
        candidates = test[
            test["Room_Occupancy_Count"] == occupancy
        ]

        if len(candidates) < count:
            raise ValueError(
                f"Not enough class {occupancy} examples"
            )

        selected.append(
            candidates.sample(
                n=count,
                random_state=RANDOM_SEED,
            )
        )

    sample = pd.concat(selected).sort_index()

    completed = load_completed_ids()

    print("Model:", ALBERT_MODEL)
    print("Placement:", PLACEMENT)
    print("Selected observations:", len(sample))
    print("Already recorded:", len(
        set(sample.index) & completed
    ))

    for number, (row_id, row) in enumerate(
        sample.iterrows(), start=1
    ):
        if int(row_id) in completed:
            continue

        print(
            f"\n[{number}/{len(sample)}] "
            f"row={row_id}, "
            f"actual={int(row['Room_Occupancy_Count'])}"
        )

        result = run_one(row_id, row, bundle)

        # Save each execution immediately.
        append_result(result)

        print(
            "Predicted:",
            result["predicted_occupancy"],
            "| Action correct:",
            result["action_correct"],
            "| Duration:",
            result["total_duration_ms"],
            "ms",
        )

        if not result["success"]:
            print(
                "FAILED:",
                result["failed_task"],
                result["error"],
            )

        # Small pause to reduce API request bursts.
        time.sleep(0.5)

    show_summary(set(sample.index))


if __name__ == "__main__":
    main()
