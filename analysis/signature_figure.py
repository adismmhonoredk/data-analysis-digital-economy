"""Draw the manuscript volatility signatures from the published figure data."""

import matplotlib.pyplot as plt
import pandas as pd
from .settings import REPOSITORY, WORKSPACE


def main():
    df = pd.read_csv(
        REPOSITORY / "results" / "fig_18_1_volatility_signatures_source.csv"
    )
    pooled = df[df.scope.eq("All primary assets")].sort_values("interval")
    sectors = [s for s in df.scope.unique() if s != "All primary assets"]

    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 9.3,
            "xtick.labelsize": 9.7,
            "ytick.labelsize": 9.7,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.3), sharey=True)
    navy = "#17324D"
    muted = "#667786"
    light = "#DDE9F0"
    colors = ["#1676A8", "#D48A00", "#16956E", "#C75900", "#C777B9"]

    # Panel A
    ax = axes[0]
    x = pooled.interval.to_numpy()
    median = pooled["median"].to_numpy()
    q25 = pooled.q25.to_numpy()
    q75 = pooled.q75.to_numpy()
    ax.fill_between(x, q25, q75, color=light, alpha=0.95, label="Middle 50% of assets")
    ax.plot(
        x,
        median,
        marker="o",
        linewidth=2.7,
        color=navy,
        label="Median across 40 assets",
    )
    ax.axhline(1, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("A. All 40 assets", fontweight="bold", pad=10)
    ax.set_ylabel("Relative measured variance\n(30-minute value = 1.00)")
    ax.set_xlabel("Sampling interval (minutes)")
    ax.set_xticks([1, 2, 5, 10, 15, 30])
    ax.set_xlim(0.3, 31.5)
    ax.set_ylim(0.985, 1.405)
    ax.grid(True, axis="both", alpha=0.25)
    ax.legend(loc="upper right", frameon=False)
    ax.annotate(
        f"1 min: {median[0] - 1:+.0%}",
        xy=(1, median[0]),
        xytext=(4.0, 1.335),
        arrowprops=dict(arrowstyle="->", lw=1, color=navy),
        color=navy,
        fontweight="bold",
    )
    ax.annotate(
        f"5 min: {median[2] - 1:+.0%}",
        xy=(5, median[2]),
        xytext=(9.2, 1.20),
        arrowprops=dict(arrowstyle="->", lw=1, color=navy),
        color=navy,
        fontweight="bold",
    )
    ax.text(
        30,
        1.008,
        "30-min reference",
        ha="right",
        va="bottom",
        fontsize=8.8,
        color=muted,
    )

    # Panel B
    ax = axes[1]
    for sector, c in zip(sectors, colors):
        part = df[df.scope.eq(sector)].sort_values("interval")
        ax.plot(
            part.interval,
            part["median"],
            marker="o",
            linewidth=2.0,
            label=sector,
            color=c,
        )
    ax.axhline(1, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("B. Same decline, different levels", fontweight="bold", pad=10)
    ax.set_xlabel("Sampling interval (minutes)")
    ax.set_xticks([1, 2, 5, 10, 15, 30])
    ax.set_xlim(0.3, 31.5)
    ax.grid(True, axis="both", alpha=0.25)
    ax.legend(loc="upper right", frameon=False)
    ax.text(
        30,
        1.008,
        "30-min reference",
        ha="right",
        va="bottom",
        fontsize=8.8,
        color=muted,
    )

    fig.suptitle(
        "Measured variance is higher at finer sampling",
        fontsize=14.5,
        fontweight="bold",
        y=0.992,
    )
    fig.text(
        0.5,
        0.925,
        "A value of 1.25 means 25% more measured variance than at 30-minute sampling.",
        ha="center",
        fontsize=10.5,
        color=muted,
    )
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#9AA8B2")
        ax.spines["bottom"].set_color("#9AA8B2")

    fig.tight_layout(rect=[0, 0, 1, 0.875])
    directory = WORKSPACE / "03_outputs" / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / "volatility-signatures.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
