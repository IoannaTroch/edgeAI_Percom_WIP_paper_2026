
import json
import time
from pathlib import Path

import joblib
import requests

from aqtp.occupancy_data import load_occupancy_data

from run_hybrid_workflow import (
    MODEL_PATH,
    preprocess,
    estimate_occupancy,
    retrieve_rules,
    reason_about_situation,
    select_action,
    validate_action,
)

OLLAMA_URL = "http://localhost:11434/api/chat"
LOCAL_MODEL = "qwen2.5:1.5b"

OUTPUT_PATH = Path("results/placement_smoke_test.json")

# Only T4 and T5 change location.
PLACEMENTS = {
    "A": {"T4": "edge", "T5": "edge"},
    "B": {"T4": "edge", "T5": "cloud"},
    "C": {"T4": "cloud", "T5": "edge"},
    "D": {"T4": "cloud", "T5": "cloud"},
}


def call_ollama(system_prompt, payload):
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": LOCAL_MODEL,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0,
                "num_predict": 512,
            },
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": json.dumps(payload),
                },
            ],
        },
        timeout=120,
    )
    response.raise_for_status()

    content = response.json()["message"]["content"]
    result = json.loads(content)

    if not isinstance(result, dict):
        raise ValueError("Ollama returned non-object JSON")

    return result


def local_reasoning(occupancy, sensors, rules):
    prompt = (
        "Analyze smart-room occupancy. "
        "Return only JSON with exactly these keys: "
        "occupancy_state, evidence, uncertainty. "
        "occupancy_state must be 'empty' or 'occupied'. "
        "evidence and uncertainty must be short strings. "
        "No nested objects. Do not invent sensor values."
    )

    result = call_ollama(
        prompt,
        {
            "occupancy_estimate": occupancy,
            "sensors": sensors,
            "building_policy": rules,
        },
    )

    if set(result) != {
        "occupancy_state",
        "evidence",
        "uncertainty",
    }:
        raise ValueError("Invalid local T4 response fields")

    if result["occupancy_state"] not in {"empty", "occupied"}:
        raise ValueError("Invalid local occupancy_state")

    if not all(
        isinstance(result[key], str)
        for key in ("evidence", "uncertainty")
    ):
        raise ValueError("Invalid local T4 text fields")

    return result


def local_action(occupancy, reasoning, rules):
    prompt = (
        "Recommend smart-building actions. "
        "Follow the supplied building policy exactly. "
        "Return only JSON with exactly three keys: "
        "lighting, ventilation, explanation. "
        "lighting must be 'on' or 'off'. "
        "ventilation must be 'eco' or 'normal'. "
        "explanation must be a short string."
    )

    result = call_ollama(
        prompt,
        {
            "occupancy_estimate": occupancy,
            "situation_reasoning": reasoning,
            "building_policy": rules,
        },
    )

    if set(result) != {
        "lighting",
        "ventilation",
        "explanation",
    }:
        raise ValueError("Invalid local T5 response fields")

    if result["lighting"] not in {"on", "off"}:
        raise ValueError("Invalid local lighting value")

    if result["ventilation"] not in {"eco", "normal"}:
        raise ValueError("Invalid local ventilation value")

    if not isinstance(result["explanation"], str):
        raise ValueError("Invalid local explanation")

    return result


def measure(function, *args):
    start = time.perf_counter()
    try:
        return function(*args), round(
            (time.perf_counter() - start) * 1000, 2
        )
    except Exception as exc:
        # Include elapsed time even when the task fails.
        duration = (time.perf_counter() - start) * 1000
        raise TaskFailure(
            str(exc), round(duration, 2)
        ) from exc


class TaskFailure(Exception):
    def __init__(self, message, duration_ms):
        super().__init__(message)
        self.duration_ms = duration_ms


def run_placement(name, placement, sensors, occupancy, rules,
                  actual):
    record = {
        "placement": name,
        "locations": placement,
        "actual_occupancy": actual,
        "predicted_occupancy": occupancy,
        "task_times_ms": {},
        "success": False,
        "policy_compliant": False,
        "action_correct": False,
        "error": None,
    }

    started = time.perf_counter()
    task = "T4"

    try:
        reasoning_function = (
            local_reasoning
            if placement["T4"] == "edge"
            else reason_about_situation
        )

        reasoning, duration = measure(
            reasoning_function, occupancy, sensors, rules
        )
        record["task_times_ms"]["T4"] = duration

        task = "T5"
        action_function = (
            local_action
            if placement["T5"] == "edge"
            else select_action
        )

        action, duration = measure(
            action_function, occupancy, reasoning, rules
        )
        record["task_times_ms"]["T5"] = duration

        task = "T6"
        validation, duration = measure(
            validate_action, action, rules
        )
        record["task_times_ms"]["T6"] = duration

        expected = (
            {"lighting": "off", "ventilation": "eco"}
            if actual == 0
            else {"lighting": "on", "ventilation": "normal"}
        )

        record["reasoning"] = reasoning
        record["action"] = action
        record["policy_compliant"] = bool(
            validation["policy_compliant"]
        )
        record["action_correct"] = (
            action.get("lighting") == expected["lighting"]
            and action.get("ventilation") == expected["ventilation"]
        )
        record["success"] = True

    except TaskFailure as exc:
        record["task_times_ms"][task] = exc.duration_ms
        record["error"] = f"{task}: {exc}"

    finally:
        record["total_ms"] = round(
            (time.perf_counter() - started) * 1000, 2
        )

    return record


def main():
    bundle = joblib.load(MODEL_PATH)
    df = load_occupancy_data()

    # One observation from the chronological test period.
    split = int(len(df) * 0.80)
    row = df.iloc[split]
    actual = int(row["Room_Occupancy_Count"])

    sensors, t1 = measure(
        preprocess, row, bundle["features"]
    )
    occupancy, t2 = measure(
        estimate_occupancy, sensors, bundle
    )
    rules, t3 = measure(
        retrieve_rules, occupancy
    )

    print("Actual occupancy:", actual)
    print("Predicted occupancy:", occupancy)
    print("Common tasks: T1, T2, T3 executed locally")
    print(f"T1={t1} ms, T2={t2} ms, T3={t3} ms")

    results = []

    for name, placement in PLACEMENTS.items():
        print(f"\nTesting placement {name}: {placement}")

        result = run_placement(
            name, placement, sensors, occupancy,
            rules, actual
        )
        results.append(result)

        print("Success:", result["success"])
        print("Action correct:", result["action_correct"])
        print("Time:", result["total_ms"], "ms")

        if result["error"]:
            print("Error:", result["error"])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(
            {
                "test_timestamp": str(row["timestamp"]),
                "row_id": int(row.name),
                "common_task_times_ms": {
                    "T1": t1,
                    "T2": t2,
                    "T3": t3,
                },
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nPLACEMENT COMPARISON")
    print("--------------------")

    for result in results:
        print(
            f"{result['placement']}: "
            f"success={result['success']}, "
            f"action_correct={result['action_correct']}, "
            f"time={result['total_ms']} ms"
        )

    print("\nSaved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
