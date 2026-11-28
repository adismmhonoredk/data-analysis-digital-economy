"""Tokenized gold versus five sector medians."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Frozen specification

from .settings import PROCESSED, WORKSPACE, SEED, OUTCOMES
from .resampling import holm_adjust, circular_block_null_means

N_BOOT = 9_999
BLOCK_LENGTH_DAYS = 14


SECTORS = [
    "Computing",
    "Culture & Entertainment",
    "Currency",
    "Decentralized Finance",
    "Smart Contract Platform",
]

WINDOWS = ["W1_00_08", "W2_08_16", "W3_16_24"]
WINDOW_LABELS = {
    "W1_00_08": "00:00–08:00",
    "W2_08_16": "08:00–16:00",
    "W3_16_24": "16:00–24:00",
}
SECTOR_LABELS = {
    "Computing": "Computing",
    "Culture & Entertainment": "Culture & entertainment",
    "Currency": "Currency",
    "Decentralized Finance": "DeFi",
    "Smart Contract Platform": "Smart-contract platforms",
}
OUTCOME_LABELS = {
    "Noise_Gap": "Noise Gap",
    "Norm_ACV1": "Normalized ACV(1)",
    "Signature_Area": "Signature Area",
    "Zero_Return_Share": "Zero-Return Share",
}
COLORS = {
    "W1_00_08": "#4F7899",
    "W2_08_16": "#B88746",
    "W3_16_24": "#17324D",
}


def build_paired_panel(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Construct PAXG-minus-sector-median differences on matched dates/windows."""
    required = {
        "asset",
        "date",
        "window",
        "dacs_sector",
        "analysis_role",
        *OUTCOMES,
    }
    missing = sorted(required - set(panel.columns))
    if missing:
        raise ValueError(f"Fixed-window panel is missing columns: {missing}")

    data = panel[list(required)].copy()
    data["date"] = pd.to_datetime(data["date"], utc=True, errors="raise")

    duplicate_rows = int(data.duplicated(["asset", "date", "window"]).sum())
    if duplicate_rows:
        raise ValueError(f"Found {duplicate_rows} duplicate asset-date-window rows.")

    crypto = data.loc[data["analysis_role"].eq("primary_sector_asset")].copy()
    paxg = data.loc[data["asset"].eq("PAXG")].copy()

    observed_sectors = set(crypto["dacs_sector"].dropna().unique())
    if observed_sectors != set(SECTORS):
        raise ValueError(
            f"Unexpected fixed-panel sectors: {sorted(observed_sectors)}; "
            f"expected {SECTORS}."
        )
    if crypto["asset"].nunique() != 40 or paxg["asset"].nunique() != 1:
        raise ValueError(
            "Expected 40 primary assets and one PAXG benchmark in the fixed panel."
        )

    expected_counts = (
        crypto[["dacs_sector", "asset"]]
        .drop_duplicates()
        .groupby("dacs_sector")["asset"]
        .nunique()
        .reindex(SECTORS)
    )

    realized_counts = (
        crypto.groupby(["date", "window", "dacs_sector"])["asset"]
        .nunique()
        .rename("sector_assets")
        .reset_index()
    )
    realized_counts["expected_assets"] = realized_counts["dacs_sector"].map(
        expected_counts
    )

    # Use one composition-complete date set for every sector, window, and outcome.
    # The fixed monthly panel can still miss an isolated day.  Dropping a date from
    # every comparison is preferable to letting a sector median change membership.
    full_crypto_group = realized_counts["sector_assets"].eq(
        realized_counts["expected_assets"]
    )
    crypto_date_complete = full_crypto_group.groupby(realized_counts["date"]).all()
    crypto_date_complete &= (
        realized_counts.groupby("date")
        .size()
        .reindex(crypto_date_complete.index, fill_value=0)
        .eq(len(WINDOWS) * len(SECTORS))
    )

    paxg_date_counts = paxg.groupby(["date", "window"]).size().unstack("window")
    paxg_date_complete = paxg_date_counts.reindex(columns=WINDOWS).eq(1).all(axis=1)
    complete_dates = crypto_date_complete.index[
        crypto_date_complete
        & paxg_date_complete.reindex(crypto_date_complete.index, fill_value=False)
    ]
    if len(complete_dates) < 0.95 * data["date"].nunique():
        raise ValueError(
            "Fewer than 95% of dates have the full 40-asset, five-sector, "
            "three-window composition."
        )

    crypto = crypto.loc[crypto["date"].isin(complete_dates)].copy()
    paxg = paxg.loc[paxg["date"].isin(complete_dates)].copy()
    realized_counts = realized_counts.loc[
        realized_counts["date"].isin(complete_dates)
    ].copy()

    sector_medians = (
        crypto.groupby(["date", "window", "dacs_sector"], observed=True)[OUTCOMES]
        .median()
        .reset_index()
        .merge(
            realized_counts[["date", "window", "dacs_sector", "sector_assets"]],
            on=["date", "window", "dacs_sector"],
            how="left",
            validate="one_to_one",
        )
    )
    paxg_values = paxg[["date", "window", *OUTCOMES]].copy()

    paired = sector_medians.merge(
        paxg_values,
        on=["date", "window"],
        suffixes=("_sector", "_paxg"),
        how="inner",
        validate="many_to_one",
    )

    rows = []
    for outcome in OUTCOMES:
        part = paired[
            [
                "date",
                "window",
                "dacs_sector",
                "sector_assets",
                f"{outcome}_sector",
                f"{outcome}_paxg",
            ]
        ].copy()
        part.columns = [
            "date",
            "window",
            "sector",
            "sector_assets",
            "sector_median",
            "paxg_value",
        ]
        part["outcome"] = outcome
        part["difference"] = part["paxg_value"] - part["sector_median"]
        rows.append(part)

    differences = pd.concat(rows, ignore_index=True)
    expected_rows = len(complete_dates) * len(WINDOWS) * len(SECTORS) * len(OUTCOMES)
    if len(differences) != expected_rows or differences["difference"].isna().any():
        raise ValueError(
            f"Incomplete paired comparison grid: got {len(differences):,}, "
            f"expected {expected_rows:,}."
        )

    return differences, expected_counts


def estimate_comparisons(differences: pd.DataFrame) -> pd.DataFrame:
    """Estimate 60 sector-specific differences with joint dependence-aware inference."""
    wide = differences.pivot(
        index="date", columns=["outcome", "window", "sector"], values="difference"
    ).sort_index()
    desired_columns = pd.MultiIndex.from_product(
        [OUTCOMES, WINDOWS, SECTORS], names=["outcome", "window", "sector"]
    )
    wide = wide.reindex(columns=desired_columns)
    if wide.isna().any().any():
        raise ValueError("The date-by-comparison matrix is not complete.")

    values = wide.to_numpy(dtype=float)
    estimates = values.mean(axis=0)
    null_draws = circular_block_null_means(
        values,
        block_length=BLOCK_LENGTH_DAYS,
        n_boot=N_BOOT,
        seed=SEED + 24_000,
    )

    # Pointwise percentile intervals, matching the original PAXG block-bootstrap logic.
    point_low = estimates + np.quantile(null_draws, 0.025, axis=0)
    point_high = estimates + np.quantile(null_draws, 0.975, axis=0)

    # Two-sided block-bootstrap p-values under the centered joint null.
    raw_p = (1 + (np.abs(null_draws) >= np.abs(estimates)[None, :]).sum(axis=0)) / (
        N_BOOT + 1
    )

    # A conservative simultaneous 95% max-t interval across all 60 comparisons.
    bootstrap_se = null_draws.std(axis=0, ddof=1)
    if (bootstrap_se <= 0).any():
        raise ValueError("At least one comparison has zero bootstrap standard error.")
    max_t = np.max(np.abs(null_draws / bootstrap_se[None, :]), axis=1)
    simultaneous_critical = float(np.quantile(max_t, 0.95))
    simultaneous_low = estimates - simultaneous_critical * bootstrap_se
    simultaneous_high = estimates + simultaneous_critical * bootstrap_se

    results = pd.DataFrame(list(wide.columns), columns=["outcome", "window", "sector"])
    results["estimate"] = estimates
    results["pointwise_ci_low"] = point_low
    results["pointwise_ci_high"] = point_high
    results["raw_block_p"] = raw_p
    results["holm_p_global_60"] = holm_adjust(raw_p)
    results["simultaneous_ci_low_global_60"] = simultaneous_low
    results["simultaneous_ci_high_global_60"] = simultaneous_high
    results["simultaneous_critical_value"] = simultaneous_critical
    results["paired_days"] = len(wide)
    results["block_length_days"] = BLOCK_LENGTH_DAYS
    results["bootstrap_draws"] = N_BOOT

    results["holm_p_within_outcome_15"] = np.nan
    for outcome in OUTCOMES:
        mask = results["outcome"].eq(outcome)
        results.loc[mask, "holm_p_within_outcome_15"] = holm_adjust(
            results.loc[mask, "raw_block_p"].to_numpy()
        )

    sector_sizes = (
        differences[["sector", "sector_assets"]]
        .drop_duplicates("sector")
        .set_index("sector")["sector_assets"]
    )
    results["sector_assets"] = results["sector"].map(sector_sizes).astype(int)
    results["pointwise_excludes_zero"] = (results["pointwise_ci_low"] > 0) | (
        results["pointwise_ci_high"] < 0
    )
    results["simultaneous_excludes_zero_global_60"] = (
        results["simultaneous_ci_low_global_60"] > 0
    ) | (results["simultaneous_ci_high_global_60"] < 0)
    results["holm_reject_global_60"] = results["holm_p_global_60"] < 0.05

    return results


def build_envelope_summary(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize whether the PAXG gap is common to all five sectors."""
    rows = []
    for (outcome, window), group in results.groupby(["outcome", "window"], sort=False):
        signs = np.sign(group["estimate"].to_numpy())
        common_sign = (
            "positive"
            if np.all(signs > 0)
            else "negative"
            if np.all(signs < 0)
            else "mixed"
        )
        rows.append(
            {
                "outcome": outcome,
                "window": window,
                "minimum_sector_gap": group["estimate"].min(),
                "maximum_sector_gap": group["estimate"].max(),
                "common_sign_across_5_sectors": common_sign,
                "sectors_pointwise_ci_excludes_zero": int(
                    group["pointwise_excludes_zero"].sum()
                ),
                "sectors_simultaneous_ci_excludes_zero_global_60": int(
                    group["simultaneous_excludes_zero_global_60"].sum()
                ),
                "sectors_holm_reject_global_60": int(
                    group["holm_reject_global_60"].sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def plot_results(results: pd.DataFrame, figure_dir: Path) -> None:
    """Create one compact four-panel forest plot using simultaneous intervals."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4), constrained_layout=True)
    y_base = np.arange(len(SECTORS))[::-1]
    offsets = {WINDOWS[0]: 0.20, WINDOWS[1]: 0.00, WINDOWS[2]: -0.20}

    for ax, outcome in zip(axes.flat, OUTCOMES):
        part = results.loc[results["outcome"].eq(outcome)].copy()
        for window in WINDOWS:
            window_part = (
                part.loc[part["window"].eq(window)].set_index("sector").reindex(SECTORS)
            )
            estimate = window_part["estimate"].to_numpy()
            low = window_part["simultaneous_ci_low_global_60"].to_numpy()
            high = window_part["simultaneous_ci_high_global_60"].to_numpy()
            ax.errorbar(
                estimate,
                y_base + offsets[window],
                xerr=np.vstack([estimate - low, high - estimate]),
                fmt="o",
                color=COLORS[window],
                ecolor=COLORS[window],
                capsize=3.5,
                markersize=5.5,
                linewidth=1.25,
                label=WINDOW_LABELS[window],
            )

        ax.axvline(0, color="#303030", lw=1.0, ls="--")
        ax.set_yticks(y_base)
        ax.set_yticklabels([SECTOR_LABELS[s] for s in SECTORS], fontsize=9.5)
        ax.set_title(
            OUTCOME_LABELS[outcome], fontsize=12.5, fontweight="bold", color="#17324D"
        )
        ax.set_xlabel("PAXG minus contemporaneous sector median")
        ax.grid(axis="x", color="#D9E1E6", linewidth=0.7, alpha=0.85)
        ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.025),
    )
    fig.suptitle(
        "PAXG versus each crypto sector\n95% simultaneous intervals across all 60 comparisons",
        fontsize=15,
        fontweight="bold",
        color="#17324D",
        y=1.075,
    )

    stem = figure_dir / "fig_paxg_vs_sector_robustness"
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.show()


def main() -> None:
    project_root = WORKSPACE
    panel_path = PROCESSED / "window_panel_confirmatory_fixed.parquet"
    tables_dir = project_root / "03_outputs" / "tables"
    figures_dir = project_root / "03_outputs" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    columns = [
        "asset",
        "date",
        "window",
        "dacs_sector",
        "analysis_role",
        *OUTCOMES,
    ]
    panel = pd.read_parquet(panel_path, columns=columns)
    original_dates = pd.to_datetime(panel["date"], utc=True, errors="raise").nunique()
    differences, expected_counts = build_paired_panel(panel)
    results = estimate_comparisons(differences)
    envelope = build_envelope_summary(results)

    result_path = tables_dir / "table_paxg_vs_sector_robustness.csv"
    envelope_path = tables_dir / "table_paxg_sector_envelope_summary.csv"

    results.to_csv(result_path, index=False)
    envelope.to_csv(envelope_path, index=False)
    plot_results(results, figures_dir)

    print("\nPAXG-versus-sector robustness check completed.")
    print(f"Loaded panel: {panel_path}")
    print(f"Fixed sector sizes: {expected_counts.to_dict()}")
    matched_dates = differences["date"].nunique()
    print(f"Matched composition-complete dates: {matched_dates:,}")
    print(f"Excluded composition-incomplete dates: {original_dates - matched_dates:,}")
    print(f"Comparisons: {len(results)} (= 4 outcomes × 3 windows × 5 sectors)")
    print(
        "Pointwise 95% intervals excluding zero: "
        f"{int(results['pointwise_excludes_zero'].sum())}/{len(results)}"
    )
    print(
        "Global 95% simultaneous intervals excluding zero: "
        f"{int(results['simultaneous_excludes_zero_global_60'].sum())}/{len(results)}"
    )
    print(
        "Holm rejections across all 60 comparisons: "
        f"{int(results['holm_reject_global_60'].sum())}/{len(results)}"
    )
    print(f"Saved detailed table: {result_path}")
    print(f"Saved 12-row envelope summary: {envelope_path}")
    print(f"Saved figure files in: {figures_dir}")


if __name__ == "__main__":
    main()
