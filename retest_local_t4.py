
import time
import joblib

from aqtp.occupancy_data import load_occupancy_data

from run_hybrid_workflow import (
    MODEL_PATH,
    preprocess,
    estimate_occupancy,
    retrieve_rules,
)

from compare_placements import local_reasoning

FAILED_ROWS = [8168, 8226, 8239, 8348]

bundle = joblib.load(MODEL_PATH)
df = load_occupancy_data()

print("LOCAL T4 RETEST")
print("---------------")

for row_id in FAILED_ROWS:
    row = df.iloc[row_id]

    sensors = preprocess(row, bundle["features"])
    occupancy = estimate_occupancy(sensors, bundle)
    rules = retrieve_rules(occupancy)

    started = time.perf_counter()

    try:
        result = local_reasoning(
            occupancy, sensors, rules
        )

        elapsed = time.perf_counter() - started

        print(f"\nRow {row_id}: PASS")
        print(f"Time: {elapsed:.2f} seconds")
        print("Reasoning:", result)

    except Exception as exc:
        print(f"\nRow {row_id}: FAIL")
        print("Error:", exc)
