from pathlib import Path
import pandas as pd
from .workflow import TASKS, enumerate_placements, placement_id
from .features import extract_features

def collect(scenarios: pd.DataFrame, executor, output: str, repeats: int = 1,
            placement_limit: int | None = None):
    placements = list(enumerate_placements())
    if placement_limit:
        placements = placements[:placement_limit]
    rows = []
    for _, scenario_row in scenarios.iterrows():
        scenario = scenario_row.to_dict()
        for placement in placements:
            for repeat in range(repeats):
                result = executor.run(scenario, placement, TASKS,
                                      seed=repeat)
                row = {
                    **extract_features(scenario, placement),
                    "scenario_id": scenario.get("scenario_id"),
                    "group_id": scenario.get("group_id"),
                    "placement_id": placement_id(placement),
                    "repeat": repeat,
                    "workflow_accuracy": result.workflow_accuracy,
                    "qos_success": int(result.workflow_accuracy >= 0.90),
                    "executor": result.metadata.get("executor", "unknown"),
                    "synthetic": bool(result.metadata.get("synthetic", False)),
                }
                for task_id, score in result.task_scores.items():
                    row[f"{task_id}_score"] = score
                rows.append(row)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return pd.DataFrame(rows)
