# Adapted from the archived notebook, cell 71.
# Original plotting and numerical checks retained; CLI paths and noninteractive backend adapted.
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# =========================================================
# 1. PATHS
# =========================================================

parser = argparse.ArgumentParser(description="Reproduce the selected Figure 7 from final CSV results.")
parser.add_argument("--results", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True, help="New output directory")
args = parser.parse_args()
root = args.results.resolve()
output = args.output.resolve()
if output == root or root in output.parents:
    raise ValueError("Output must be outside the input results directory")
for name in ("Final_Figure7_hourly_data.csv", "Global_DAR.csv", "Global_statistics.csv"):
    if not (root / name).is_file():
        raise FileNotFoundError(root / name)
output.mkdir(parents=True, exist_ok=False)

def display(value):
    print(value.to_string(index=False) if hasattr(value, "to_string") else value)

df = pd.read_csv(
    root / "Final_Figure7_hourly_data.csv"
)

global_dar = pd.read_csv(
    root / "Global_DAR.csv"
)

global_stats = pd.read_csv(
    root / "Global_statistics.csv"
)

# =========================================================
# 2. SELECT FINAL CONFIGURATION
# =========================================================

data = df[
    (df["condition"] == "PROGRESSIVE")
    & (df["experiment"] == "E2_DETECTED")
    & (df["calendar"] == "MISSED_DAILY_INPUT")
].copy()

assert len(data) == 7 * 168

assert not data.duplicated(
    ["zone", "TimeBin"]
).any()

# Verify that all seven zones are present

assert set(data["zone"]) == set(range(7))

# =========================================================
# 3. PUBLICATION STYLE
# =========================================================

plt.style.use("default")

plt.rcParams.update({

    "font.family": "DejaVu Sans",
    "font.size": 11,

    "axes.labelsize": 12,
    "axes.linewidth": 0.7,

    "xtick.labelsize": 10,
    "ytick.labelsize": 10,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",

    "figure.facecolor": "white",
    "axes.facecolor": "white",

    "savefig.facecolor": "white"
})

COLOR_CPS = "#1565C0"
COLOR_BASELINE = "#C62828"

COLOR_NDVI = "#2E7D32"
COLOR_MODEL = "#D99716"

COLOR_GRID = "#D5D5D5"
COLOR_BOUNDARY = "#999999"

loads = [1, 2, 5, 10, 30]

boundaries = np.linspace(0, 7, 6)

phase_alpha = [
    0.000,
    0.012,
    0.025,
    0.045,
    0.075
]

# Exact hourly bin boundaries

edges = np.arange(169) / 24

# =========================================================
# 4. FIGURE LAYOUT
# =========================================================

fig, axes = plt.subplots(

    9, 1,

    figsize=(12.5, 9.5),

    sharex=True,

    gridspec_kw={
        "height_ratios": [
            0.38,
            0.38,
            1, 1, 1, 1, 1, 1, 1
        ]
    }
)

# =========================================================
# 5. CONGESTION BACKGROUND
# =========================================================

def add_congestion_background(ax):

    for i, load in enumerate(loads):

        ax.axvspan(

            boundaries[i],
            boundaries[i + 1],

            color=COLOR_BASELINE,
            alpha=phase_alpha[i],

            linewidth=0,
            zorder=0
        )

        if i > 0:

            ax.axvline(

                boundaries[i],

                color=COLOR_BOUNDARY,
                linestyle=":",
                linewidth=0.8,

                zorder=1
            )

# =========================================================
# 6. EXTERNAL SOURCE ELIGIBILITY
# =========================================================

eligibility = (

    data.groupby("TimeBin")[[
        "ndvi_eligible",
        "model_eligible"
    ]]

    .mean()
    .sort_index()
)

assert len(eligibility) == 168

assert np.array_equal(
    eligibility.index.to_numpy(),
    np.arange(168)
)

source_panels = [

    (
        axes[0],
        "NDVI",
        "ndvi_eligible",
        COLOR_NDVI
    ),

    (
        axes[1],
        "MODEL",
        "model_eligible",
        COLOR_MODEL
    )
]

for ax, label, column, color in source_panels:

    values = (
        eligibility[column].to_numpy() * 100
    )

    assert np.all(
        (values >= 0) & (values <= 100)
    )

    ax.set_facecolor("#F2F2F2")

    ax.stairs(

        values,
        edges,

        baseline=0,
        fill=True,

        color=color,
        alpha=0.85,

        linewidth=0
    )

    ax.set_ylim(0, 100)

    ax.set_yticks([0, 100])
    ax.set_yticklabels(["0", "100%"])

    ax.tick_params(
        axis="y",
        labelsize=8,
        length=2
    )

    ax.text(

        -0.075,
        0.5,
        label,

        transform=ax.transAxes,

        ha="right",
        va="center",

        fontsize=10,
        fontweight="bold",

        clip_on=False
    )

    for boundary in boundaries[1:-1]:

        ax.axvline(

            boundary,

            color=COLOR_BOUNDARY,
            linestyle=":",
            linewidth=0.8,

            zorder=3
        )

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.tick_params(
        axis="x",
        bottom=False,
        labelbottom=False
    )

# =========================================================
# 7. TRAFFIC LOAD LABELS
# =========================================================

for i, load in enumerate(loads):

    midpoint = (
        boundaries[i]
        + boundaries[i + 1]
    ) / 2

    axes[0].text(

        midpoint,
        1.30,

        f"{load}×",

        transform=axes[0].get_xaxis_transform(),

        ha="center",
        va="bottom",

        color=COLOR_BASELINE,

        fontsize=12,
        fontweight="bold"
    )

# =========================================================
# 8. SEVEN MANAGEMENT ZONES
# =========================================================

for zone in range(7):

    ax = axes[zone + 2]

    sub = (

        data[data["zone"] == zone]

        .sort_values("TimeBin")
    )

    assert len(sub) == 168

    assert np.array_equal(

        sub["TimeBin"].to_numpy(),
        np.arange(168)
    )

    cps = sub[
        "cps_available"
    ].to_numpy()

    baseline = sub[
        "baseline_available"
    ].to_numpy()

    assert np.all(
        (cps >= 0) & (cps <= 1)
    )

    assert np.all(
        (baseline >= 0) & (baseline <= 1)
    )

    # -----------------------------------------------------
    # Background
    # -----------------------------------------------------

    add_congestion_background(ax)

    # -----------------------------------------------------
    # Actual hourly availability
    # No smoothing or interpolation
    # -----------------------------------------------------

    ax.stairs(

        cps,
        edges,

        baseline=None,

        color=COLOR_CPS,
        linewidth=1.9,

        zorder=4
    )

    ax.stairs(

        baseline,
        edges,

        baseline=None,

        color=COLOR_BASELINE,
        linewidth=1.6,

        linestyle="--",

        zorder=5
    )

    # -----------------------------------------------------
    # Zone labels outside plotting area
    # -----------------------------------------------------

    ax.text(

        -0.075,
        0.5,

        f"Z{zone}",

        transform=ax.transAxes,

        ha="right",
        va="center",

        fontsize=12,
        fontweight="bold",

        color="#222222",

        clip_on=False
    )

    # -----------------------------------------------------
    # Axes
    # -----------------------------------------------------

    ax.set_xlim(0, 7)

    ax.set_ylim(-0.045, 1.065)

    ax.set_yticks([
        0, 0.5, 1
    ])

    ax.set_yticklabels([
        "0", "0.5", "1"
    ])

    ax.grid(

        axis="y",

        color=COLOR_GRID,
        linestyle=":",

        linewidth=0.65,

        alpha=0.8
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color("#777777")
    ax.spines["bottom"].set_color("#BBBBBB")

    ax.tick_params(

        axis="y",
        direction="out",

        length=3,
        width=0.6
    )

    if zone != 6:

        ax.tick_params(
            axis="x",
            bottom=False,
            labelbottom=False
        )

# =========================================================
# 9. COMMON AXIS LABELS
# =========================================================

fig.text(

    0.021,
    0.45,

    "Hourly Decision Availability Rate",

    rotation=90,

    ha="center",
    va="center",

    fontsize=12,
    fontweight="bold"
)

axes[-1].set_xticks(
    np.arange(0, 7.1, 0.5)
)

axes[-1].set_xlabel(

    "Simulation Time (days)",

    fontsize=12,
    fontweight="bold",

    labelpad=8
)

# =========================================================
# 10. COMMON LEGEND
# =========================================================

handles = [

    Line2D(

        [0], [0],

        color=COLOR_CPS,
        linewidth=2,

        label="Proposed CPS"
    ),

    Line2D(

        [0], [0],

        color=COLOR_BASELINE,
        linewidth=1.8,

        linestyle="--",

        label="Controlled single-source baseline"
    )
]

fig.legend(

    handles=handles,

    loc="upper center",

    bbox_to_anchor=(0.55, 0.993),

    ncol=2,

    frameon=False,

    fontsize=11,

    handlelength=3,

    columnspacing=2.5
)

# =========================================================
# 11. FINAL SPACING
# =========================================================

fig.subplots_adjust(

    left=0.165,
    right=0.985,

    bottom=0.065,
    top=0.91,

    hspace=0.20
)

# =========================================================
# 12. EXPORT FINAL PUBLICATION FIGURE
# =========================================================

destination = (
    output / "Figure7_Final_E2_Intermittent"
)

fig.savefig(

    destination.with_suffix(".pdf"),

    bbox_inches="tight",
    pad_inches=0.06
)

fig.savefig(

    destination.with_suffix(".svg"),

    bbox_inches="tight",
    pad_inches=0.06
)

fig.savefig(

    destination.with_suffix(".png"),

    dpi=600,

    bbox_inches="tight",
    pad_inches=0.06
)

plt.close(fig)

# =========================================================
# 13. VERIFY UNCHANGED NUMERICAL RESULTS
# =========================================================

stats = global_dar[

    (global_dar["condition"] == "PROGRESSIVE")

    & (global_dar["experiment"] == "E2_DETECTED")

    & (global_dar["calendar"] == "MISSED_DAILY_INPUT")
]

assert len(stats) == 1

baseline_dar = float(
    stats["baseline_available"].iloc[0]
)

cps_dar = float(
    stats["cps_available"].iloc[0]
)

gain = cps_dar - baseline_dar

assert np.isclose(
    baseline_dar,
    54.9287,
    atol=0.0001
)

assert np.isclose(
    cps_dar,
    95.0528,
    atol=0.0001
)

assert np.isclose(
    gain,
    40.1241,
    atol=0.0001
)

ci = global_stats[

    (global_stats["condition"] == "PROGRESSIVE")

    & (global_stats["experiment"] == "E2_DETECTED")

    & (global_stats["calendar"] == "MISSED_DAILY_INPUT")
]

print("\n" + "=" * 55)
print("FINAL PUBLICATION FIGURE GENERATED")
print("=" * 55)

print(f"Baseline DAR : {baseline_dar:.4f}%")
print(f"CPS DAR      : {cps_dar:.4f}%")
print(f"Gain         : {gain:.4f} pp")

print("\n95% confidence intervals:")

display(

    ci[

        ci["metric"].isin([

            "baseline_available",
            "cps_available",
            "gain_pp"
        ])

    ][[
        "metric",
        "n",
        "mean",
        "ci95_low",
        "ci95_high"
    ]].round(4)
)

print("\nNumerical results: UNCHANGED")

print("\nGenerated files:")

for extension in [".pdf", ".svg", ".png"]:

    file = destination.with_suffix(extension)

    assert file.is_file()
    assert file.stat().st_size > 0

    print(file.name)

print("\nSaved in:", output)
