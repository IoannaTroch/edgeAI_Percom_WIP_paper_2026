from dataclasses import dataclass
from itertools import product
from typing import Iterable
import networkx as nx

@dataclass(frozen=True)
class Task:
    task_id: str
    agent_id: str
    task_type: str
    complexity: float
    requires_llm: bool = False

TASKS = (
    Task("T1", "context_agent", "sensor_preprocessing", 0.2, False),
    Task("T2", "context_agent", "semantic_interpretation", 0.6, True),
    Task("T3", "knowledge_agent", "contextual_retrieval", 0.5, True),
    Task("T4", "reasoning_agent", "situation_reasoning", 0.9, True),
    Task("T5", "decision_agent", "action_selection", 0.7, True),
    Task("T6", "execution_agent", "action_validation", 0.4, False),
)

EDGES = (
    ("T1", "T2"),
    ("T2", "T3"),
    ("T2", "T4"),
    ("T3", "T4"),
    ("T4", "T5"),
    ("T5", "T6"),
)

def build_workflow() -> nx.DiGraph:
    graph = nx.DiGraph()
    for task in TASKS:
        graph.add_node(task.task_id, task=task)
    graph.add_edges_from(EDGES)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Workflow must be a DAG")
    return graph

def enumerate_placements(task_ids: Iterable[str] | None = None):
    ids = list(task_ids or [t.task_id for t in TASKS])
    for bits in product((0, 1), repeat=len(ids)):
        yield {task_id: ("cloud" if bit else "edge")
               for task_id, bit in zip(ids, bits)}

def placement_id(placement: dict[str, str]) -> str:
    return "".join("1" if placement[t.task_id] == "cloud" else "0" for t in TASKS)
