
import json
import os
import re
import time
from pathlib import Path

import joblib
import pandas as pd
import requests
from dotenv import load_dotenv

from aqtp.occupancy_data import load_occupancy_data

load_dotenv()

MODEL_PATH = Path("models/occupancy_rf.joblib")
OUTPUT_PATH = Path("results/hybrid_workflow.json")

API_KEY = os.getenv("ALBERT_API_KEY")
ALBERT_MODEL = os.getenv("ALBERT_MODEL")
API_URL = os.getenv(
    "ALBERT_API_URL",
    "https://albert.api.etalab.gouv.fr/v1/chat/completions",
)

if not API_KEY or not ALBERT_MODEL:
    raise RuntimeError(
        "Set ALBERT_API_KEY and ALBERT_MODEL in .env"
    )

# Illustrative building policy, not a real operating standard.
RULES = {
    "empty": {
        "lighting": "off",
        "ventilation": "eco",
    },
    "occupied": {
        "lighting": "on",
        "ventilation": "normal",
    },
}

ALLOWED_LIGHTING = {"on", "off"}
ALLOWED_VENTILATION = {"eco", "normal"}


def timed_task(name, location, function, *args):
    start = time.perf_counter()
    result = function(*args)
    duration_ms = (time.perf_counter() - start) * 1000

    print(f"{name} [{location}]: {duration_ms:.2f} ms")
    return result, {
        "task": name,
        "location": location,
        "duration_ms": round(duration_ms, 2),
    }


def preprocess(row, features):
    values = row[features].apply(pd.to_numeric, errors="coerce")

    if values.isna().any():
        raise ValueError("Missing or nonnumeric sensor values")

    return {name: float(values[name]) for name in features}


def estimate_occupancy(sensors, bundle):
    model = bundle["model"]
    features = bundle["features"]

    frame = pd.DataFrame(
        [[sensors[name] for name in features]],
        columns=features,
    )

    return int(model.predict(frame)[0])


def retrieve_rules(occupancy):
    key = "empty" if occupancy == 0 else "occupied"

    return {
        "occupancy_state": key,
        "required_actions": RULES[key],
        "policy_description": (
            "If the room is empty, lighting must be off "
            "and ventilation must be eco. "
            "If occupied, lighting must be on "
            "and ventilation must be normal."
        ),
    }


def call_albert(system_prompt, user_payload):
    response = requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": ALBERT_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(user_payload),
                },
            ],
            "temperature": 0,
            "max_completion_tokens": 256,
        },
        timeout=90,
    )
    response.raise_for_status()

    return response.json()["choices"][0]["message"]["content"]


def parse_json_object(text):
    if not isinstance(text, str):
        raise ValueError("Albert returned no text")

    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )

    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise ValueError("No JSON object in Albert response")
        value = json.loads(match.group(0))

    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")

    return value


def reason_about_situation(occupancy, sensors, rules):
    prompt = (
        "You are a smart-building situation reasoning agent. "
        "Analyze the supplied occupancy estimate and sensor data. "
        "Treat the occupancy estimate as an estimate, not a fact. "
        "Do not invent sensor values. "
        "Return only JSON with keys "
        "'occupancy_interpretation' and 'reasoning'. "
        "Keep reasoning brief."
    )

    raw = call_albert(
        prompt,
        {
            "occupancy_estimate": occupancy,
            "sensors": sensors,
            "building_policy": rules,
        },
    )

    return parse_json_object(raw)


def select_action(occupancy, reasoning, rules):
    prompt = (
        "You are a building action recommendation agent. "
        "Recommend actions consistent with the supplied policy. "
        "Return only JSON with keys 'lighting', 'ventilation', "
        "and 'explanation'. "
        "Lighting must be 'on' or 'off'. "
        "Ventilation must be 'eco' or 'normal'."
    )

    raw = call_albert(
        prompt,
        {
            "occupancy_estimate": occupancy,
            "situation_reasoning": reasoning,
            "building_policy": rules,
        },
    )

    return parse_json_object(raw)


def validate_action(action, rules):
    lighting = action.get("lighting")
    ventilation = action.get("ventilation")

    valid_format = (
        lighting in ALLOWED_LIGHTING
        and ventilation in ALLOWED_VENTILATION
    )

    expected = rules["required_actions"]

    policy_compliant = (
        valid_format
        and lighting == expected["lighting"]
        and ventilation == expected["ventilation"]
    )

    return {
        "valid_format": valid_format,
        "policy_compliant": policy_compliant,
        "approved": policy_compliant,
        "expected_actions": expected,
    }


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. "
            "Run train_occupancy_ml.py first."
        )

    bundle = joblib.load(MODEL_PATH)
    df = load_occupancy_data()

    # Demo only: first row of the chronological test period.
    # This avoids selecting a training observation.
    split = int(len(df) * 0.80)
    row = df.iloc[split]

    task_metrics = []

    start_total = time.perf_counter()

    sensors, metric = timed_task(
        "T1_preprocessing",
        "edge",
        preprocess,
        row,
        bundle["features"],
    )
    task_metrics.append(metric)

    occupancy, metric = timed_task(
        "T2_occupancy_estimation",
        "edge",
        estimate_occupancy,
        sensors,
        bundle,
    )
    task_metrics.append(metric)

    rules, metric = timed_task(
        "T3_context_retrieval",
        "edge",
        retrieve_rules,
        occupancy,
    )
    task_metrics.append(metric)

    reasoning, metric = timed_task(
        "T4_situation_reasoning",
        "cloud",
        reason_about_situation,
        occupancy,
        sensors,
        rules,
    )
    task_metrics.append(metric)

    action, metric = timed_task(
        "T5_action_selection",
        "cloud",
        select_action,
        occupancy,
        reasoning,
        rules,
    )
    task_metrics.append(metric)

    validation, metric = timed_task(
        "T6_action_validation",
        "edge",
        validate_action,
        action,
        rules,
    )
    task_metrics.append(metric)

    total_ms = (time.perf_counter() - start_total) * 1000

    actual_occupancy = int(row["Room_Occupancy_Count"])

    output = {
        "model": ALBERT_MODEL,
        "timestamp": str(row["timestamp"]),
        "actual_occupancy": actual_occupancy,
        "predicted_occupancy": occupancy,
        "occupancy_correct": occupancy == actual_occupancy,
        "reasoning": reasoning,
        "recommended_action": action,
        "validation": validation,
        "task_metrics": task_metrics,
        "total_duration_ms": round(total_ms, 2),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print("\nHYBRID WORKFLOW RESULTS")
    print("-----------------------")
    print("Actual occupancy:", actual_occupancy)
    print("Predicted occupancy:", occupancy)
    print("Occupancy correct:", output["occupancy_correct"])
    print("Reasoning:", reasoning)
    print("Recommended action:", action)
    print("Policy compliant:", validation["policy_compliant"])
    print(f"Total duration: {total_ms:.2f} ms")
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

