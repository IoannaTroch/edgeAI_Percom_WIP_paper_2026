from typing import TypedDict
from langgraph.graph import StateGraph, START, END
import json
import requests

def call_local_llm(system_prompt, payload):
    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "qwen2.5:1.5b",
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(payload),
                },
            ],
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": 512,
            },
        },
        timeout=120,
    )

    response.raise_for_status()

    content = response.json()["message"]["content"]
    return json.loads(content)

from run_hybrid_workflow import call_albert

def normalize_action(response):
    if isinstance(response, dict):
        action = response

    elif isinstance(response, str):
        text = response.strip()

        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()

        action = json.loads(text)

    else:
        raise ValueError(
            f"Unexpected action response type: {type(response).__name__}"
        )

    if not isinstance(action, dict):
        raise ValueError("Action must be a JSON object")

    if set(action) != {"lighting", "ventilation"}:
        raise ValueError(f"Unexpected action fields: {list(action)}")

    if action["lighting"] not in {"on", "off"}:
        raise ValueError("Invalid lighting value")

    if action["ventilation"] not in {"normal", "eco"}:
        raise ValueError("Invalid ventilation value")

    return action

def call_cloud_llm(system_prompt, payload):
    response = call_albert(system_prompt, payload)
    return normalize_action(response)

class AgentState(TypedDict):
    occupancy: int
    confidence: float
    evidence_checked: bool
    action: dict
    valid: bool
    revisions: int
    trace: list[str]
    action_location: str
    reasoning_location: str
    reasoning: dict
    reasoning_valid: bool
    sensors: dict
    sensor_evidence: dict


def perception(state: AgentState):
    return {
        "trace": state["trace"] + [
            f"Perception: occupancy={state['occupancy']}, "
            f"confidence={state['confidence']:.2f}"
        ]
    }


def planning(state: AgentState):
    return {
        "trace": state["trace"] + ["Planning: evaluating evidence"]
    }


def route_evidence(state: AgentState):
    if state["confidence"] < 0.70 and not state["evidence_checked"]:
        return "evidence"
    return "action"


def evidence_tool(state: AgentState):
    sensors = state["sensors"]

    evidence = {
        "motion": {
            "S6_PIR": sensors["S6_PIR"],
            "S7_PIR": sensors["S7_PIR"],
        },
        "co2": {
            "S5_CO2": sensors["S5_CO2"],
            "S5_CO2_Slope": sensors["S5_CO2_Slope"],
        },
        "sound": {
            "S1_Sound": sensors["S1_Sound"],
            "S2_Sound": sensors["S2_Sound"],
            "S3_Sound": sensors["S3_Sound"],
            "S4_Sound": sensors["S4_Sound"],
        },
        "light": {
            "S1_Light": sensors["S1_Light"],
            "S2_Light": sensors["S2_Light"],
            "S3_Light": sensors["S3_Light"],
            "S4_Light": sensors["S4_Light"],
        },
    }

    return {
        "sensor_evidence": evidence,
        "evidence_checked": True,
        "trace": state["trace"] + [
            "Evidence tool: real sensor measurements retrieved"
        ],
    }

def reasoning_agent(state: AgentState):
    system_prompt = (
        "You are a smart-building reasoning agent. "
        "Analyze the occupancy estimate and available evidence. "
        "Return ONLY a JSON object with exactly these keys: "
        "occupancy_state, evidence, uncertainty. "
        "occupancy_state must be 'empty' or 'occupied'. "
        "evidence and uncertainty must be strings. "
        "Do not invent sensor measurements."
    )

    payload = {
        "predicted_occupancy": state["occupancy"],
        "prediction_confidence": state["confidence"],
        "sensor_evidence": state["sensor_evidence"],
        "evidence_checked": state["evidence_checked"],
    }

    location = state["reasoning_location"]

    if location == "edge":
        response = call_local_llm(system_prompt, payload)
    elif location == "cloud":
        response = call_albert(system_prompt, payload)
    else:
        raise ValueError(f"Unknown reasoning location: {location}")

    # Parse either a JSON object or JSON inside Markdown fences.
    if isinstance(response, dict):
        reasoning = response
    elif isinstance(response, str):
        text = response.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        reasoning = json.loads(text)
    else:
        raise ValueError("Unexpected reasoning response type")

    required = {"occupancy_state", "evidence", "uncertainty"}

    if not isinstance(reasoning, dict) or set(reasoning) != required:
        raise ValueError(f"Invalid reasoning structure: {reasoning}")

    if reasoning["occupancy_state"] not in {"empty", "occupied"}:
        raise ValueError("Invalid occupancy_state")

    if not all(isinstance(reasoning[k], str) for k in ("evidence", "uncertainty")):
        raise ValueError("Evidence and uncertainty must be strings")

    return {
        "reasoning": reasoning,
        "reasoning_valid": True,
        "trace": state["trace"] + [
            f"Reasoning agent ({location}): {reasoning}"
        ],
    }

def action_agent(state: AgentState):
    system_prompt = (
        "You are a smart-building action agent. "
        "Use the occupancy estimate and reasoning to recommend "
        "lighting and ventilation settings. "
        "Return ONLY valid JSON with exactly these keys: "
        "lighting, ventilation. "
        "Lighting must be 'on' or 'off'. "
        "Ventilation must be 'normal' or 'eco'. "
        "Explain nothing outside the JSON."
    )

    payload = {
        "occupancy": state["occupancy"],
        "confidence": state["confidence"],
        "evidence_checked": state["evidence_checked"],
        "reasoning": state["reasoning"],
    }

    location = state["action_location"]

    if location == "edge":
        action = normalize_action(
            call_local_llm(system_prompt, payload)
        )
    elif location == "cloud":
        action = call_cloud_llm(system_prompt, payload)
    else:
        raise ValueError(f"Unknown location: {location}")

    return {
        "action": action,
        "trace": state["trace"] + [
            f"Action agent ({location}): {action}"
        ],
    }


def verification(state: AgentState):
    occupied = state["occupancy"] > 0
    expected = {
        "lighting": "on" if occupied else "off",
        "ventilation": "normal" if occupied else "eco",
    }

    valid = state["action"] == expected

    return {
        "valid": valid,
        "trace": state["trace"] + [
            f"Verification: valid={valid}"
        ]
    }


def route_verification(state: AgentState):
    if state["valid"]:
        return "finish"
    if state["revisions"] < 1:
        return "revise"
    return "finish"


def revision_agent(state: AgentState):
    return {
        "revisions": state["revisions"] + 1,
        "trace": state["trace"] + [
            "Revision agent: revising the action"
        ]
    }


builder = StateGraph(AgentState)

builder.add_node("perception", perception)
builder.add_node("planning", planning)
builder.add_node("evidence_tool", evidence_tool)
builder.add_node("reasoning_agent", reasoning_agent)
builder.add_node("action_agent", action_agent)
builder.add_node("verification", verification)
builder.add_node("revision_agent", revision_agent)

builder.add_edge(START, "perception")
builder.add_edge("perception", "planning")

builder.add_conditional_edges(
    "planning",
    route_evidence,
    {
        "evidence": "evidence_tool",
        "action": "reasoning_agent",
    },
)

builder.add_edge("reasoning_agent", "action_agent")
builder.add_edge("evidence_tool", "planning")
builder.add_edge("action_agent", "verification")

builder.add_conditional_edges(
    "verification",
    route_verification,
    {
        "finish": END,
        "revise": "revision_agent",
    },
)

builder.add_edge("revision_agent", "action_agent")

graph = builder.compile()


if __name__ == "__main__":
    import joblib
    import pandas as pd

    from aqtp.occupancy_data import load_occupancy_data
    from run_hybrid_workflow import MODEL_PATH

    df = load_occupancy_data()
    bundle = joblib.load(MODEL_PATH)

    features = bundle["features"]
    model = bundle["model"]

    # Select observations strictly after the training cutoff.
    train_end = pd.to_datetime(bundle["train_end"])

    test_df = df.loc[
        pd.to_datetime(df["timestamp"]) > train_end
    ].copy()

    if test_df.empty:
        raise ValueError(
            f"No observations found after training cutoff {train_end}"
        )

    # Find the least-confident observation in the held-out set.
    X_test = test_df[features]
    probabilities = model.predict_proba(X_test)
    confidences = probabilities.max(axis=1)

    least_confident_position = int(confidences.argmin())
    row = test_df.iloc[least_confident_position]

    print("Selected test row:", least_confident_position)
    print("Lowest RF confidence:", round(float(confidences.min()), 3))

    X = pd.DataFrame(
        [[row[feature] for feature in features]],
        columns=features,
    )

    predicted_occupancy = int(model.predict(X)[0])
    confidence = float(model.predict_proba(X)[0].max())

    sensors = {
        feature: float(row[feature])
        for feature in features
    }

    initial_state = {
        "occupancy": predicted_occupancy,
        "confidence": confidence,
        "sensors": sensors,
        "sensor_evidence": {},
        "evidence_checked": False,
        "reasoning_location": "edge",
        "action_location": "edge",
        "reasoning": {},
        "reasoning_valid": False,
        "action": {},
        "valid": False,
        "revisions": 0,
        "trace": [],
    }

    result = graph.invoke(initial_state)

    print("\nREAL-DATA AGENTIC WORKFLOW")
    print("=" * 55)
    print("Actual occupancy:", int(row["Room_Occupancy_Count"]))
    print("Predicted occupancy:", predicted_occupancy)
    print("RF confidence:", round(confidence, 3))
    print("Placement: A (edge/edge)")

    for step in result["trace"]:
        print(step)

    print("\nFinal action:", result["action"])
    print("Policy valid:", result["valid"])
    print("Revisions:", result["revisions"])

    expected_occupied = int(row["Room_Occupancy_Count"]) > 0
    expected_action = {
        "lighting": "on" if expected_occupied else "off",
        "ventilation": "normal" if expected_occupied else "eco",
    }

    action_correct = result["action"] == expected_action

    print("Action correct against ground truth:", action_correct)