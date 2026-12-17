from dataclasses import dataclass
import os
import random
import requests

@dataclass
class ExecutionResult:
    workflow_accuracy: float
    task_scores: dict[str, float]
    task_outputs: dict[str, str]
    metadata: dict

class MockExecutor:
    """Synthetic executor for software tests only. Never use its results as research data."""
    def run(self, scenario: dict, placement: dict[str, str], tasks, seed: int = 0):
        rng = random.Random(f"{seed}-{scenario.get('scenario_id')}-{placement}")
        task_scores = {}
        outputs = {}
        # Synthetic location effect solely to exercise the pipeline.
        for task in tasks:
            base = 0.91 if placement[task.task_id] == "cloud" else 0.84
            score = max(0.0, min(1.0, base - 0.12 * task.complexity + rng.uniform(-0.08, 0.08)))
            task_scores[task.task_id] = score
            outputs[task.task_id] = "MOCK_OUTPUT_NOT_REAL_MODEL_INFERENCE"
        return ExecutionResult(
            workflow_accuracy=sum(task_scores.values()) / len(task_scores),
            task_scores=task_scores,
            task_outputs=outputs,
            metadata={"executor": "mock", "synthetic": True},
        )

class AlbertAdapter:
    """
    Integration placeholder. Implement the request/response contract from current
    official Albert API docs before use. This class intentionally guesses no endpoint
    path, JSON schema, or response field.
    """
    def __init__(self):
        self.api_url = os.getenv("ALBERT_API_URL")
        self.api_key = os.getenv("ALBERT_API_KEY")
        self.model = os.getenv("ALBERT_MODEL")
        if not all((self.api_url, self.api_key, self.model)):
            raise RuntimeError("Set ALBERT_API_URL, ALBERT_API_KEY, and ALBERT_MODEL in .env")

    def generate(self, prompt: str) -> str:
        raise NotImplementedError(
            "Implement this method using the current Albert API documentation: "
            "confirm URL, auth header, request JSON, model field, and response parsing. "
            "Do not assume OpenAI compatibility without checking."
        )
