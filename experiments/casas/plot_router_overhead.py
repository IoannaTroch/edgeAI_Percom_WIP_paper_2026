
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------------------
# 1. Experimental results (mean ± SD)
# -----------------------------------------

strategies = [
    "Random",
    "Confidence-only",
    "Context-aware",
]

means = [0.0680, 0.1850, 0.2713]
stds = [0.0024, 0.0353, 0.0266]

# -----------------------------------------
# 2. Output directory
# -----------------------------------------

output = Path("results/casas")
output.mkdir(parents=True, exist_ok=True)

# -----------------------------------------
# 3. Create figure
# -----------------------------------------

fig, ax = plt.subplots(figsize=(4.5, 2.8))

bars = ax.bar(
    strategies,
    means,
    yerr=stds,
    capsize=4,
    width=0.55,
    color=["#B8C6D9", "#75AADB", "#2B668F"],
    edgecolor="black",
    linewidth=0.8,
    error_kw={
        "elinewidth": 1.1,
        "capthick": 1.1,
    },
)

# -----------------------------------------
# 4. Increase font sizes
# -----------------------------------------

ax.set_ylabel(
    "Routing decision latency (µs)",
    fontsize=14,
)

ax.tick_params(
    axis="x",
    labelsize=13,
)

ax.tick_params(
    axis="y",
    labelsize=12,
)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.25,
)

ax.set_axisbelow(True)

# Larger numerical labels above bars
for bar, mean, sd in zip(bars, means, stds):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        mean + sd + 0.008,
        f"{mean:.4f}",
        ha="center",
        va="bottom",
        fontsize=13,
    )

ax.set_ylim(0, 0.37)

plt.tight_layout()

# -----------------------------------------
# 5. Save figure
# -----------------------------------------

fig.savefig(
    output / "routing_latency.pdf",
    bbox_inches="tight",
)

fig.savefig(
    output / "routing_latency.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()

print("Figures saved:")
print(output / "routing_latency.pdf")
print(output / "routing_latency.png")
