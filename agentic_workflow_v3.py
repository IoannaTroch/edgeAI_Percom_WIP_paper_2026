import json
from typing import TypedDict

import requests
from langgraph.graph import END, START, StateGraph

from run_hybrid_workflow import call_albert
from aqtp.action_policy import expected_action


def parse_json_object(response):
    """Accept a dictionary, raw JSON, or JSON in a Markdown code fence."""
    if isinstance(response, dict):
        value = response
    elif isinstance(response, str):
        text = response.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        value = json.loads(text)
    else:
        raise ValueError(f"Unexpected response type: {type(response).__name__}")
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def normalize_action(response):
    action = parse_json_object(response)

    # Some LLM responses wrap the action in a json_output field.
    if set(action) == {"json_output"} and isinstance(action["json_output"], dict):
        action = action["json_output"]

    if set(action) != {"lighting", "ventilation"}:
        raise ValueError(
            f"Invalid action response: {json.dumps(action, ensure_ascii=False)}"
        )
    if action["lighting"] not in {"on", "off"}:
        raise ValueError("Invalid lighting value")

    if action["ventilation"] not in {"eco", "normal", "boost"}:
        raise ValueError("Invalid ventilation value")
    return action


def normalize_reasoning(response):
    reasoning = parse_json_object(response)
    required = {"occupancy_state", "evidence", "uncertainty"}
    if set(reasoning) != required:
        raise ValueError(f"Invalid reasoning keys: {list(reasoning)}")
    if reasoning["occupancy_state"] not in {"empty", "occupied"}:
        raise ValueError("Invalid occupancy_state")
    if not all(isinstance(reasoning[k], str) for k in ("evidence", "uncertainty")):
        raise ValueError("Evidence and uncertainty must be strings")
    return reasoning


def call_local_llm(system_prompt, payload):
    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "qwen2.5:1.5b",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(payload)},
            ],
            "format": "json",
            "stream": False,
            "options": {"temperature": 0, "num_predict": 512},
        },
        timeout=120,
    )
    response.raise_for_status()
    return parse_json_object(response.json()["message"]["content"])


def call_llm(location, system_prompt, payload):
    if location == "edge":
        return call_local_llm(system_prompt, payload)
    if location == "cloud":
        return call_albert(system_prompt, payload)
    raise ValueError(f"Unknown agent location: {location}")


class AgentState(TypedDict):
    occupancy: int
    confidence: float
    sensors: dict
    sensor_evidence: dict
    evidence_checked: bool
    reasoning_location: str
    action_location: str
    reasoning: dict
    reasoning_valid: bool
    action: dict
    valid: bool
    revisions: int
    feedback: str
    trace: list[str]


def perception(state: AgentState):
    return {"trace": state["trace"] + [
        f"Perception: predicted occupancy={state['occupancy']}, "
        f"RF confidence={state['confidence']:.3f}, "
        f"CO2={state['sensors']['S5_CO2']:.1f} ppm"
    ]}


def planning(state: AgentState):
    return {"trace": state["trace"] + ["Planning: checking whether additional evidence is needed"]}


def route_evidence(state: AgentState):
    if state["confidence"] < 0.70 and not state["evidence_checked"]:
        return "evidence"
    return "reasoning"


def evidence_tool(state: AgentState):
    s = state["sensors"]
    evidence = {
        "motion": {k: s[k] for k in ("S6_PIR", "S7_PIR")},
        "co2": {k: s[k] for k in ("S5_CO2", "S5_CO2_Slope")},
        "sound": {k: s[k] for k in ("S1_Sound", "S2_Sound", "S3_Sound", "S4_Sound")},
        "light": {k: s[k] for k in ("S1_Light", "S2_Light", "S3_Light", "S4_Light")},
    }
    return {
        "sensor_evidence": evidence,
        "evidence_checked": True,
        "trace": state["trace"] + ["Evidence tool: real sensor measurements retrieved"],
    }


def reasoning_agent(state: AgentState):

    system_prompt = (
        "You are a smart-building occupancy reasoning agent. "
        "Determine whether the room is currently empty or occupied. "
        "Consider the RF occupancy prediction and confidence, but do not "
        "automatically accept the prediction. Independently evaluate "
        "the raw PIR motion, sound, light, temperature, CO2, and CO2 slope "
        "measurements. Sensor readings can be noisy or ambiguous. "
        "CO2 alone does not prove current occupancy. "
        "When evidence conflicts, weigh its reliability and explain "
        "your decision without inventing measurements. "
        "Return ONLY a JSON object with exactly these keys: "
        "occupancy_state, evidence, uncertainty. "
        "occupancy_state must be 'empty' or 'occupied'. "
        "evidence and uncertainty must be strings. "
        "Do not recommend lighting or ventilation settings. ""Keep evidence to one short sentence of at most 20 words. ""Keep uncertainty to one short sentence of at most 12 words. ""Do not use Markdown, bullet points, or code fences. ""Return compact JSON on a single line."
    )

    payload = {
        "predicted_occupancy": state["occupancy"],
        "rf_confidence": state["confidence"],
        "sensors": state["sensors"],
        "evidence_checked": state["evidence_checked"],
        "sensor_evidence": state["sensor_evidence"],
    }

    location = state["reasoning_location"]
    reasoning = normalize_reasoning(
        call_llm(location, system_prompt, payload)
    )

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
        "Use the reasoning agent's occupancy_state as the occupancy "
        "assessment for the final action. "
        "Do not substitute the RF occupancy prediction for this assessment. "
        "Follow this experimental policy exactly: "
        "If occupancy_state is 'empty': "
        "lighting='off', ventilation='eco'. "
        "If occupancy_state is 'occupied' and CO2 >= 800 ppm: "
        "lighting='on', ventilation='boost'. "
        "If occupancy_state is 'occupied' and CO2 < 800 ppm: "
        "lighting='on', ventilation='normal'. "
        "Return ONLY valid JSON with exactly two keys: "
        "lighting, ventilation. "
        "If verifier feedback is supplied, correct the previous action."
    )

    payload = {
        "occupancy_assessment": state["reasoning"],
        "co2_ppm": state["sensors"]["S5_CO2"],
        "verifier_feedback": state["feedback"],
    }

    location = state["action_location"]
    action = normalize_action(
        call_llm(location, system_prompt, payload)
    )

    return {
        "action": action,
        "trace": state["trace"] + [
            f"Action agent ({location}): {action}"
        ],
    }


def verification(state: AgentState):

    # Verify against the reasoning assessment, not RF or ground truth.
    occupancy_state = state["reasoning"]["occupancy_state"]
    assessed_occupancy = 0 if occupancy_state == "empty" else 1

    expected = expected_action(
        assessed_occupancy,
        state["sensors"]["S5_CO2"]
    )

    valid = state["action"] == expected

    feedback = "" if valid else (
        f"Action is inconsistent with the reasoning assessment "
        f"{occupancy_state} and CO2 "
        f"{state['sensors']['S5_CO2']:.1f} ppm. "
        f"Required action: {json.dumps(expected)}."
    )

    return {
        "valid": valid,
        "feedback": feedback,
        "trace": state["trace"] + [
            f"Verification: policy_valid={valid}"
        ],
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
        "trace": state["trace"] + [f"Revision agent: {state['feedback']}"],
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
builder.add_conditional_edges("planning", route_evidence, {
    "evidence": "evidence_tool", "reasoning": "reasoning_agent"
})
builder.add_edge("evidence_tool", "planning")
builder.add_edge("reasoning_agent", "action_agent")
builder.add_edge("action_agent", "verification")
builder.add_conditional_edges("verification", route_verification, {
    "finish": END, "revise": "revision_agent"
})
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
    train_end = pd.to_datetime(bundle["train_end"])
    test_df = df.loc[pd.to_datetime(df["timestamp"]) > train_end].copy()
    if test_df.empty:
        raise ValueError(f"No observations found after training cutoff {train_end}")

    # Select the least-confident held-out observation to exercise the evidence branch.
    probabilities = model.predict_proba(test_df[features])
    position = int(probabilities.max(axis=1).argmin())
    row = test_df.iloc[position]
    X = pd.DataFrame([[row[k] for k in features]], columns=features)
    predicted_occupancy = int(model.predict(X)[0])
    confidence = float(model.predict_proba(X)[0].max())
    sensors = {k: float(row[k]) for k in features}

    initial_state: AgentState = {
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
        "feedback": "",
        "trace": [],
    }
    result = graph.invoke(initial_state)
    true_occupancy = int(row["Room_Occupancy_Count"])
    reference = expected_action(true_occupancy, sensors["S5_CO2"])

    print("\nAQTP V2 — REAL-DATA AGENTIC WORKFLOW")
    print("=" * 55)
    print("Selected test row:", position)
    print("Actual occupancy:", true_occupancy)
    print("Predicted occupancy:", predicted_occupancy)
    print("RF confidence:", round(confidence, 3))
    print("CO2 (ppm):", sensors["S5_CO2"])
    print("Placement: A (edge/edge)")
    for step in result["trace"]:
        print(step)
    print("\nFinal action:", result["action"])
    print("Policy valid (against RF prediction):", result["valid"])
    print("Expected action (against ground truth):", reference)
    print("Action correct against ground truth:", result["action"] == reference)
    print("Revisions:", result["revisions"])
