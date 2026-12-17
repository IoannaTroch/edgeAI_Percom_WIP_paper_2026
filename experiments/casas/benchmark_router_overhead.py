
import csv
import json
import random
import statistics
import time
from pathlib import Path

import matplotlib.pyplot as plt

from experiments.casas.context_aware_router import policy, route


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE = Path("results/casas")

INPUT = BASE / "aruba_context_natural_1000.jsonl"
OUTPUT = BASE / "aruba_router_overhead_three_baselines.csv"
RAW_OUTPUT = BASE / "aruba_router_overhead_rounds.csv"

ROUNDS = 30

BASE.mkdir(parents=True, exist_ok=True)

contexts = [
    json.loads(line)
    for line in INPUT.read_text().splitlines()
    if line.strip()
]

confidence_threshold = policy["confidence_threshold"]
minimum_support = policy["minimum_support"]


# --------------------------------------------------
# 2. Context information
# --------------------------------------------------

def spatial_info(context):
    spatial = context["spatial_context"]

    room = spatial["historically_most_likely_next_room"]

    confidence = spatial[
        "observed_next_room_probabilities"
    ].get(room, 0.0)

    support = spatial["room_transition_support"]

    return room, confidence, support


# --------------------------------------------------
# 3. Routing strategies
# --------------------------------------------------

rng = random.Random(42)


def random_selection(context):
    return rng.random() < 0.711


def confidence_only(context):
    _, confidence, _ = spatial_info(context)
    return confidence >= confidence_threshold


def context_aware(context):
    room, confidence, support = spatial_info(context)

    if confidence < confidence_threshold:
        return False

    if support < minimum_support:
        return False

    behavioral_candidates = context[
        "behavioral_context"
    ]["candidate_sensors"]

    if not behavioral_candidates:
        return False

    behavioral_room = behavioral_candidates[0]["room"]

    return behavioral_room == room


methods = {
    "Random": random_selection,
    "Confidence-only": confidence_only,
    "Context-aware": context_aware,
}


# --------------------------------------------------
# 4. Verify context-aware implementation
# --------------------------------------------------

for context in contexts:
    expected = (
        route(context)["execution"] == "LOCAL_FAST_PATH"
    )

    assert context_aware(context) == expected, (
        "Context-aware benchmark differs "
        "from actual implemented router"
    )


# --------------------------------------------------
# 5. Warm-up
# --------------------------------------------------

for method in methods.values():
    for context in contexts:
        method(context)


# --------------------------------------------------
# 6. Benchmark routing latency
# --------------------------------------------------

samples = {name: [] for name in methods}
counts = {name: [] for name in methods}

names = list(methods)

for round_index in range(ROUNDS):

    # Rotate strategy order between rounds.
    order = (
        names[round_index % len(names):]
        + names[:round_index % len(names)]
    )

    for name in order:
        method = methods[name]

        start = time.perf_counter_ns()

        selected = sum(
            bool(method(context))
            for context in contexts
        )

        elapsed_ns = time.perf_counter_ns() - start

        # Mean microseconds per decision.
        latency_us = (
            elapsed_ns / len(contexts) / 1000
        )

        samples[name].append(latency_us)
        counts[name].append(selected)


# --------------------------------------------------
# 7. Summary statistics
# --------------------------------------------------

rows = []

for name in names:
    values = samples[name]

    rows.append({
        "strategy": name,
        "mean_us": round(
            statistics.mean(values), 4
        ),
        "std_us": round(
            statistics.stdev(values), 4
        ),
        "mean_selected": round(
            statistics.mean(counts[name]), 1
        ),
        "rounds": ROUNDS,
        "scenarios_per_round": len(contexts),
    })


with OUTPUT.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=rows[0].keys()
    )

    writer.writeheader()
    writer.writerows(rows)


# --------------------------------------------------
# 8. Save individual measurements
# --------------------------------------------------

with RAW_OUTPUT.open("w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow(["round", *names])

    for i in range(ROUNDS):
        writer.writerow([
            i + 1,
            *[samples[name][i] for name in names]
        ])


# --------------------------------------------------
# 9. Generate Matplotlib bar chart
# --------------------------------------------------

plot_names = [
    "Random",
    "Confidence-only",
    "Context-aware",
]

plot_labels = [
    "Random",
    "Confidence",
    "Context-Aware",
]

means = [
    statistics.mean(samples[name])
    for name in plot_names
]

stds = [
    statistics.stdev(samples[name])
    for name in plot_names
]

fig, ax = plt.subplots(figsize=(5, 3))

bars = ax.bar(
    plot_labels,
    means,
    yerr=stds,
    capsize=5,
    width=0.55,
    edgecolor="black",
    linewidth=0.8,
    color=["#B8C6D9", "#75AADB", "#2B668F"],
    error_kw={
        "elinewidth": 1.1,
        "capthick": 1.1,
    },
)

ax.set_ylabel("Routing decision latency (µs)")
ax.set_xlabel("Routing strategy")

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.3,
)

ax.set_axisbelow(True)

# Display mean latency above each bar.
for bar, mean, std in zip(bars, means, stds):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        mean + std + 0.008,
        f"{mean:.3f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )

ax.set_ylim(
    0,
    max(m + s for m, s in zip(means, stds)) * 1.2,
)

plt.tight_layout()

# Save publication-ready formats.
fig.savefig(
    BASE / "routing_overhead_barplot.pdf",
    bbox_inches="tight",
)

fig.savefig(
    BASE / "routing_overhead_barplot.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()


# --------------------------------------------------
# 10. Print results
# --------------------------------------------------

print("\nROUTING SELECTION BENCHMARK")
print("=" * 65)

print(f"Contexts: {len(contexts)}")
print(f"Rounds: {ROUNDS}")

print("\nLatency: mean +/- SD (µs per decision)\n")

for row in rows:
    print(
        f"{row['strategy']:<20} "
        f"{row['mean_us']:.4f} +/- "
        f"{row['std_us']:.4f} µs "
        f"| selected: {row['mean_selected']:.1f}"
    )

print("\nSaved files:")
print(f"  {OUTPUT}")
print(f"  {RAW_OUTPUT}")
print(f"  {BASE / 'routing_overhead_barplot.pdf'}")
print(f"  {BASE / 'routing_overhead_barplot.png'}")

print(
    "\nNote: Measurements exclude context "
    "construction, I/O, LLM inference, "
    "and end-to-end execution."
)
