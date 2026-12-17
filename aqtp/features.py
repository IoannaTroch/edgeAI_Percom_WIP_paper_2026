from .workflow import TASKS, build_workflow

def extract_features(scenario: dict, placement: dict[str, str]) -> dict:
    graph = build_workflow()
    edge_count = sum(v == "edge" for v in placement.values())
    cloud_count = len(placement) - edge_count
    transitions = sum(
        placement[u] != placement[v] for u, v in graph.edges
    )
    edge_to_cloud = sum(placement[u] == "edge" and placement[v] == "cloud"
                        for u, v in graph.edges)
    cloud_to_edge = sum(placement[u] == "cloud" and placement[v] == "edge"
                        for u, v in graph.edges)
    result = {
        "edge_count": edge_count,
        "cloud_count": cloud_count,
        "placement_transitions": transitions,
        "edge_to_cloud_edges": edge_to_cloud,
        "cloud_to_edge_edges": cloud_to_edge,
        "workflow_depth": max(__import__("networkx").dag_longest_path_length(graph), 0),
        "scenario_complexity": float(scenario.get("scenario_complexity", 0.5) or 0.5),
        "input_size": float(scenario.get("input_size", 1.0) or 1.0),
    }
    for task in TASKS:
        result[f"{task.task_id}_cloud"] = int(placement[task.task_id] == "cloud")
        result[f"{task.task_id}_complexity"] = task.complexity
    return result
