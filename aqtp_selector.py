
import json
from pathlib import Path
from statistics import mean

from scipy.stats import beta

V1 = Path("results/placement_experiment_12.jsonl")
V2 = Path("results/placement_experiment_12_v2.jsonl")

# Research target
TARGET_ACCURACY = 0.90
CONFIDENCE = 0.95

# Exploratory threshold only; NOT a QoS guarantee.
EXPLORATORY_THRESHOLD = 0.80

PLACEMENTS = {
    "A": "Edge T4 / Edge T5",
    "B": "Edge T4 / Cloud T5",
    "C": "Cloud T4 / Edge T5",
    "D": "Cloud T4 / Cloud T5",
}


def load_records(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing experiment: {path}")

    records = []

    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def lower_confidence_bound(successes, trials):
    """
    One-sided 95% Clopper-Pearson lower bound
    for a Bernoulli success probability.

    This is descriptive for our pilot because
    the sample was class-balanced, not representative.
    """
    if trials == 0 or successes == 0:
        return 0.0

    return float(
        beta.ppf(
            1 - CONFIDENCE,
            successes,
            trials - successes + 1,
        )
    )


def summarize(records, placement):
    selected = [
        r for r in records
        if r["placement"] == placement
    ]

    if not selected:
        return None

    total = len(selected)
    correct = sum(
        bool(r.get("action_correct", False))
        for r in selected
    )
    completed = sum(
        bool(r.get("success", False))
        for r in selected
    )

    times = [
        float(r.get("full_workflow_ms", r["total_ms"]))
        for r in selected
    ]

    return {
        "placement": placement,
        "description": PLACEMENTS[placement],
        "trials": total,
        "completed": completed,
        "correct": correct,
        "observed_accuracy": correct / total,
        "completion_rate": completed / total,
        "mean_wall_ms": mean(times),
        "accuracy_lower_bound": lower_confidence_bound(
            correct, total
        ),
    }


def main():
    v1 = load_records(V1)
    v2 = load_records(V2)

    # Use the updated local model for A, B, C.
    # D is retained as a historical reference only.
    results = []

    for placement in PLACEMENTS:
        source = v1 if placement == "D" else v2
        summary = summarize(source, placement)

        if summary is None:
            continue

        summary["version"] = (
            "V1 (historical)" if placement == "D"
            else "V2"
        )
        results.append(summary)

    print("\nAQTP PLACEMENT SELECTOR")
    print("=======================")

    for r in results:
        print(f"\n{r['placement']}: {r['description']}")
        print("  Dataset:", r["version"])
        print(
            f"  Correct: {r['correct']}/{r['trials']}"
        )
        print(
            f"  Observed accuracy: "
            f"{r['observed_accuracy']:.3f}"
        )
        print(
            f"  Completion rate: "
            f"{r['completion_rate']:.3f}"
        )
        print(
            f"  Mean wall time: "
            f"{r['mean_wall_ms']:.2f} ms"
        )
        print(
            f"  One-sided lower bound: "
            f"{r['accuracy_lower_bound']:.3f}"
        )

    # D is from V1, so do not rank it against V2.
    comparable = [
        r for r in results
        if r["version"] == "V2"
    ]

    exploratory = [
        r for r in comparable
        if r["observed_accuracy"]
        >= EXPLORATORY_THRESHOLD
    ]

    print("\nEXPLORATORY SELECTION")
    print("---------------------")

    if exploratory:
        best = min(
            exploratory,
            key=lambda r: r["mean_wall_ms"],
        )

        print(
            f"Recommended: {best['placement']}"
        )
        print(best["description"])
        print(
            "Reason: lowest observed mean wall time "
            "among V2 placements above the "
            "exploratory accuracy threshold."
        )
    else:
        best = None
        print("No placement meets the exploratory threshold.")

    # This is only a statistical screen on action correctness.
    # It is NOT certification of the original workflow QoS.
    candidates = [
        r for r in comparable
        if r["accuracy_lower_bound"]
        >= TARGET_ACCURACY
    ]

    print("\nRESEARCH QoS STATUS")
    print("-------------------")

    if not candidates:
        print("NO CERTIFIED FEASIBLE PLACEMENT")
        print(
            "None passes even the preliminary "
            "confidence-bound screen."
        )
    else:
        print(
            "Some placements pass the preliminary "
            "confidence-bound screen."
        )
        print(
            "Full workflow QoS certification is "
            "still required."
        )

    output = {
        "target_accuracy": TARGET_ACCURACY,
        "confidence": CONFIDENCE,
        "exploratory_threshold": EXPLORATORY_THRESHOLD,
        "exploratory_choice": (
            best["placement"] if best else None
        ),
        "certified_feasible": False,
        "certification_note": (
            "The pilot does not independently certify "
            "P(workflow accuracy >= 0.90) >= 0.95."
        ),
        "results": results,
    }

    path = Path("results/aqtp_selector_result.json")
    path.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print("\nSaved to:", path)


if __name__ == "__main__":
    main()
