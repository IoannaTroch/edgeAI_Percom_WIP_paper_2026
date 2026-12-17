from agentic_workflow_two_agents import graph

placements = {
    "A": ("edge", "edge"),
    "B": ("edge", "cloud"),
    "C": ("cloud", "edge"),
    "D": ("cloud", "cloud"),
}

for name, (reasoning_location, action_location) in placements.items():
    print(f"\n{'=' * 55}")
    print(f"PLACEMENT {name}: {reasoning_location}/{action_location}")
    print("=" * 55)

    initial_state = {
        "occupancy": 3,
        "confidence": 0.55,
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

    try:
        result = graph.invoke(initial_state)

        print("Final action:", result["action"])
        print("Valid:", result["valid"])
        print("Revisions:", result["revisions"])

        for step in result["trace"]:
            if "Reasoning agent" in step or "Action agent" in step:
                print(step)

    except Exception as error:
        print("FAILED:", type(error).__name__, str(error))