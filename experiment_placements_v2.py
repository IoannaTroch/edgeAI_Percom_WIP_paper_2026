
import json
import time
from pathlib import Path

import joblib
import pandas as pd

from aqtp.occupancy_data import load_occupancy_data

from run_hybrid_workflow import (
    MODEL_PATH,
    preprocess,
    estimate_occupancy,
    retrieve_rules,
)

from compare_placements import (
    PLACEMENTS,
    run_placement,
)

OUTPUT_PATH = Path("results/placement_experiment_12_v2.jsonl")
SEED = 2026
SAMPLE_PER_CLASS = {0: 4, 2: 4, 3: 4}


def save_record(record):
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")
        file.flush()


def load_records():
    records = {}

    if not OUTPUT_PATH.exists():
        return records

    with OUTPUT_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            key = (record["row_id"], record["placement"])
            records[key] = record

    return records


def select_observations(df):
    # Same chronological split as the RF training script.
    split = int(len(df) * 0.80)
    test = df.iloc[split:]

    selected = []

    for occupancy, count in SAMPLE_PER_CLASS.items():
        candidates = test[
            test["Room_Occupancy_Count"] == occupancy
        ]

        selected.append(
            candidates.sample(
                n=count,
                random_state=SEED,
            )
        )

    return pd.concat(selected).sort_index()


def run_experiment():
    bundle = joblib.load(MODEL_PATH)
    df = load_occupancy_data()
    sample = select_observations(df)

    existing = load_records()

    print("AQTP PLACEMENT EXPERIMENT")
    print("-------------------------")
    print("Observations:", len(sample))
    print("Placements:", list(PLACEMENTS))
    print("Planned executions:", len(sample) * len(PLACEMENTS))
    print("Existing records:", len(existing))
    print("Albert rate limiting: enabled")
    print()

    for index, (row_id, row) in enumerate(
        sample.iterrows(), start=1
    ):
        row_id = int(row_id)
        actual = int(row["Room_Occupancy_Count"])

        pending = [
            name for name in ("A", "B", "C")
            if (row_id, name) not in existing
        ]

        if not pending:
            print(f"[{index}/12] Row {row_id}: already done")
            continue

        print(
            f"\n[{index}/12] Row {row_id}, "
            f"actual occupancy={actual}"
        )

        # T1-T3 are shared across placements.
        common_started = time.perf_counter()

        try:
            t1_start = time.perf_counter()
            sensors = preprocess(row, bundle["features"])
            t1_ms = (time.perf_counter() - t1_start) * 1000

            t2_start = time.perf_counter()
            occupancy = estimate_occupancy(sensors, bundle)
            t2_ms = (time.perf_counter() - t2_start) * 1000

            t3_start = time.perf_counter()
            rules = retrieve_rules(occupancy)
            t3_ms = (time.perf_counter() - t3_start) * 1000

            common_times = {
                "T1": round(t1_ms, 2),
                "T2": round(t2_ms, 2),
                "T3": round(t3_ms, 2),
            }

        except Exception as exc:
            # A shared-task failure affects every pending placement.
            for name in pending:
                record = {
                    "row_id": row_id,
                    "timestamp": str(row["timestamp"]),
                    "placement": name,
                    "locations": PLACEMENTS[name],
                    "actual_occupancy": actual,
                    "predicted_occupancy": None,
                    "occupancy_correct": False,
                    "success": False,
                    "action_correct": False,
                    "policy_compliant": False,
                    "task_times_ms": {},
                    "common_task_times_ms": {},
                    "total_ms": round(
                        (time.perf_counter() - common_started)
                        * 1000, 2
                    ),
                    "error": f"Shared task failure: {exc}",
                }
                save_record(record)
                existing[(row_id, name)] = record

            continue

        for name in pending:
            print(
                f"  Placement {name}: "
                f"T4={PLACEMENTS[name]['T4']}, "
                f"T5={PLACEMENTS[name]['T5']}"
            )

            result = run_placement(
                name,
                PLACEMENTS[name],
                sensors,
                occupancy,
                rules,
                actual,
            )

            result.update({
                "row_id": row_id,
                "timestamp": str(row["timestamp"]),
                "occupancy_correct": occupancy == actual,
                "common_task_times_ms": common_times,
                "full_workflow_ms": round(
                    result["total_ms"]
                    + sum(common_times.values()),
                    2,
                ),
            })

            # Each placement is saved immediately.
            save_record(result)
            existing[(row_id, name)] = result

            print(
                "    Success:", result["success"],
                "| Action correct:", result["action_correct"],
                "| T4-T6 time:", result["total_ms"], "ms"
            )

            if result["error"]:
                print("    Error:", result["error"])

    show_summary(sample, existing)


def show_summary(sample, records):
    print("\nAQTP PLACEMENT EXPERIMENT RESULTS")
    print("---------------------------------")

    sample_ids = set(int(i) for i in sample.index)

    for name in PLACEMENTS:
        rows = [
            record
            for (row_id, placement), record in records.items()
            if row_id in sample_ids and placement == name
        ]

        if not rows:
            print(f"{name}: no results")
            continue

        total = len(rows)
        successes = sum(bool(r["success"]) for r in rows)
        correct = sum(bool(r["action_correct"]) for r in rows)
        occupancy_correct = sum(
            bool(r["occupancy_correct"]) for r in rows
        )

        # Includes failed attempts, which count as incorrect.
        mean_time = sum(
            r.get("full_workflow_ms", r["total_ms"])
            for r in rows
        ) / total

        print(f"\nPlacement {name}")
        print(f"  Executions: {total}")
        print(f"  Successful: {successes}/{total}")
        print(f"  Action correct: {correct}/{total}")
        print(
            f"  Occupancy correct: "
            f"{occupancy_correct}/{total}"
        )
        print(f"  Mean wall time: {mean_time:.2f} ms")

    print("\nSaved to:", OUTPUT_PATH)


if __name__ == "__main__":
    run_experiment()
