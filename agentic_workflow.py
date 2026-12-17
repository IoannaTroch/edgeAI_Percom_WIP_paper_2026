from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class AgentState(TypedDict):
    occupancy: int
    confidence: float
    evidence_checked: bool
    action: dict
    valid: bool
    revisions: int
    trace: list[str]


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
    return {
        "evidence_checked": True,
        "trace": state["trace"] + [
            "Evidence tool: additional sensor evidence retrieved"
        ]
    }


def action_agent(state: AgentState):
    occupied = state["occupancy"] > 0

    action = {
        "lighting": "on" if occupied else "off",
        "ventilation": "normal" if occupied else "eco",
    }

    return {
        "action": action,
        "trace": state["trace"] + [
            f"Action agent: {action}"
        ]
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
        "action": "action_agent",
    },
)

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
    initial_state = {
        "occupancy": 3,
        "confidence": 0.55,
        "evidence_checked": False,
        "action": {},
        "valid": False,
        "revisions": 0,
        "trace": [],
    }

    result = graph.invoke(initial_state)

    print("\nAGENTIC WORKFLOW TRACE")
    print("=" * 50)

    for step in result["trace"]:
        print(step)

    print("\nFinal action:", result["action"])
    print("Valid:", result["valid"])
    print("Revisions:", result["revisions"])
    