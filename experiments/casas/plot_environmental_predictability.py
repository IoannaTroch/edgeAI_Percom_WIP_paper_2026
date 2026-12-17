import matplotlib.pyplot as plt
from pathlib import Path

# CASAS Aruba experimental results
models = [
    "Persistence",
    "Spatial",
    "Temporal",
    "Behavioral",
]

accuracy = [64.70, 72.10, 72.40, 74.90]

output = Path("results/casas")
output.mkdir(parents=True, exist_ok=True)

# IEEE-friendly figure
fig, ax = plt.subplots(figsize=(4.5, 2.5))

bars = ax.barh(
    models,
    accuracy,
    color=["#B8C6D9", "#75AADB", "#75AADB", "#2B668F"],
    edgecolor="black",
    linewidth=0.7,
    height=0.55,
)

ax.invert_yaxis()
ax.set_xlim(0, 90)
ax.set_xlabel("Next-room prediction accuracy (%)")
ax.set_xticks([0, 20, 40, 60, 80])

ax.grid(axis="x", linestyle="--", alpha=0.25)
ax.set_axisbelow(True)

for bar, value in zip(bars, accuracy):
    ax.text(
        value + 1,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.2f}%",
        va="center",
        fontsize=9,
    )

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

fig.savefig(
    output / "environmental_predictability.pdf",
    bbox_inches="tight",
)
fig.savefig(
    output / "environmental_predictability.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()

print("Figure saved to results/casas/")
