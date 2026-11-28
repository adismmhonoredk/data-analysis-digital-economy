"""Synchronized UTC-window inference and block-length sensitivity."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


# Fixed audit specification

from .settings import PROCESSED, WORKSPACE, TABLES, REPOSITORY, SEED, OUTCOMES
from .resampling import holm_adjust, circular_block_null_means

N_BOOT = 9_999
H3_BLOCK_DAYS = 14
PAXG_BLOCK_DAYS = [7, 14, 28, 56]
HAC_LAGS_MONTHS = [3, 6, 9, 12]


OUTCOME_LABELS = {
    "Noise_Gap": "Noise Gap",
    "Norm_ACV1": "Normalized ACV(1)",
    "Signature_Area": "Signature Area",
    "Zero_Return_Share": "Zero-Return Share",
}

WINDOWS = ["W1_00_08", "W2_08_16", "W3_16_24"]
WINDOW_LABELS = {
    "W1_00_08": "00:00–08:00",
    "W2_08_16": "08:00–16:00",
    "W3_16_24": "16:00–24:00",
}

CONTRASTS = [
    ("W1_00_08", "W2_08_16"),
    ("W2_08_16", "W3_16_24"),
    ("W1_00_08", "W3_16_24"),
]

SECTORS = [
    "Computing",
    "Culture & Entertainment",
    "Currency",
    "Decentralized Finance",
    "Smart Contract Platform",
]

SECTOR_LABELS = {
    "Computing": "Computing",
    "Culture & Entertainment": "Culture & entertainment",
    "Currency": "Currency",
    "Decentralized Finance": "DeFi",
    "Smart Contract Platform": "Smart-contract platforms",
}

COLORS = ["#4F7899", "#B88746", "#17324D", "#8A5A83"]


# Paths and general helpers


def save_figure(fig: plt.Figure, directory: Path, stem: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in [
        (".png", {"dpi": 300}),
        (".pdf", {}),
        (".svg", {}),
    ]:
        fig.savefig(directory / f"{stem}{suffix}", bbox_inches="tight", **kwargs)


def circular_indices(
    rng: np.random.Generator,
    n_draws: int,
    n_dates: int,
    block_length: int,
) -> np.ndarray:
    """Circular moving-block indices; every series receives the same dates."""
    block = int(min(max(1, block_length), n_dates))
    n_blocks = math.ceil(n_dates / block)
    starts = rng.integers(0, n_dates, size=(n_draws, n_blocks))
    offsets = np.arange(block)
    return ((starts[..., None] + offsets) % n_dates).reshape(n_draws, -1)[:, :n_dates]


# A. H2: HAC lag sensitivity


def hac_trend(series: pd.Series, maxlags: int) -> dict[str, float]:
    """OLS linear trend with Bartlett Newey-West covariance (no correction)."""
    values = pd.Series(series).astype(float).dropna().reset_index(drop=True)
    time_index = np.arange(len(values), dtype=float)
    y = values.to_numpy(float)
    x = np.column_stack([np.ones(len(y)), time_index])
    xtx_inverse = np.linalg.inv(x.T @ x)
    coefficients = xtx_inverse @ (x.T @ y)
    residuals = y - x @ coefficients

    # Newey-West/Bartlett long-run covariance, matching the notebook's
    # statsmodels HAC specification with use_t=True and no finite-sample factor.
    scores = x * residuals[:, None]
    meat = scores.T @ scores
    for lag in range(1, int(maxlags) + 1):
        weight = 1.0 - lag / (int(maxlags) + 1.0)
        lag_covariance = scores[lag:].T @ scores[:-lag]
        meat += weight * (lag_covariance + lag_covariance.T)
    covariance = xtx_inverse @ meat @ xtx_inverse
    standard_error = float(np.sqrt(covariance[1, 1]))
    t_value = float(coefficients[1] / standard_error)
    degrees_of_freedom = len(y) - x.shape[1]
    p_two_sided = float(2 * stats.t.sf(abs(t_value), df=degrees_of_freedom))
    critical = float(stats.t.ppf(0.975, df=degrees_of_freedom))
    return {
        "slope_per_month": float(coefficients[1]),
        "hac_se": standard_error,
        "t_value": t_value,
        "p_two_sided": p_two_sided,
        "p_convergence_one_sided": float(stats.t.cdf(t_value, df=degrees_of_freedom)),
        "ci_low": float(coefficients[1] - critical * standard_error),
        "ci_high": float(coefficients[1] + critical * standard_error),
        "n_months": int(len(values)),
    }


def run_h2_hac_sensitivity(dispersion: pd.DataFrame) -> pd.DataFrame:
    if "year_month" not in dispersion.columns:
        raise ValueError("monthly_fixed_panel_dispersion.csv lacks year_month.")
    ordered = dispersion.sort_values("year_month").reset_index(drop=True)
    rows: list[dict] = []
    for lag in HAC_LAGS_MONTHS:
        for outcome in OUTCOMES:
            column = f"MAD_{outcome}"
            if column not in ordered.columns:
                raise ValueError(f"Dispersion table lacks {column}.")
            rows.append(
                {
                    "outcome": outcome,
                    "dispersion_measure": "MAD",
                    "hac_lag_months": lag,
                    **hac_trend(ordered[column], maxlags=lag),
                }
            )

    results = pd.DataFrame(rows)
    results["holm_p_two_sided_within_lag_4"] = np.nan
    results["holm_p_convergence_within_lag_4"] = np.nan
    for lag in HAC_LAGS_MONTHS:
        mask = results["hac_lag_months"].eq(lag)
        results.loc[mask, "holm_p_two_sided_within_lag_4"] = holm_adjust(
            results.loc[mask, "p_two_sided"].to_numpy()
        )
        results.loc[mask, "holm_p_convergence_within_lag_4"] = holm_adjust(
            results.loc[mask, "p_convergence_one_sided"].to_numpy()
        )

    results["two_sided_direction"] = np.select(
        [
            (results["slope_per_month"] > 0)
            & (results["holm_p_two_sided_within_lag_4"] < 0.05),
            (results["slope_per_month"] < 0)
            & (results["holm_p_two_sided_within_lag_4"] < 0.05),
        ],
        ["divergence", "convergence"],
        default="no_directional_change",
    )
    return results


def plot_h2(results: pd.DataFrame, figure_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.3), constrained_layout=True)
    for ax, outcome, color in zip(axes.flat, OUTCOMES, COLORS):
        part = results.loc[results["outcome"].eq(outcome)].sort_values("hac_lag_months")
        ax.errorbar(
            part["hac_lag_months"],
            part["slope_per_month"],
            yerr=np.vstack(
                [
                    part["slope_per_month"] - part["ci_low"],
                    part["ci_high"] - part["slope_per_month"],
                ]
            ),
            marker="o",
            color=color,
            capsize=4,
            linewidth=1.4,
        )
        ax.axhline(0, color="#333333", linestyle="--", linewidth=0.9)
        ax.set_title(OUTCOME_LABELS[outcome], fontweight="bold", color="#17324D")
        ax.set_xlabel("Newey–West lag (months)")
        ax.set_ylabel("Monthly MAD trend")
        ax.set_xticks(HAC_LAGS_MONTHS)
        ax.grid(axis="y", color="#D9E1E6", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "H2 trend estimates across HAC lag choices", fontsize=14, fontweight="bold"
    )
    save_figure(fig, figure_dir, "final_audit_fig_h2_hac_lag_sensitivity")
    plt.show()


# Common composition-complete daily panel


def prepare_daily_panel(
    panel: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Index]:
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
        raise ValueError(f"Fixed-window panel lacks columns: {missing}")

    data = panel[list(required)].copy()
    data["date"] = pd.to_datetime(data["date"], utc=True, errors="raise")
    if data.duplicated(["asset", "date", "window"]).any():
        raise ValueError("Duplicate asset-date-window rows found in the saved panel.")

    primary = data.loc[data["analysis_role"].eq("primary_sector_asset")].copy()
    paxg = data.loc[data["asset"].eq("PAXG")].copy()
    if primary["asset"].nunique() != 40 or paxg["asset"].nunique() != 1:
        raise ValueError("Expected 40 primary assets and one PAXG benchmark.")

    primary_finite = primary[OUTCOMES].notna().all(axis=1)
    primary_counts = (
        primary.loc[primary_finite]
        .groupby(["date", "window"])["asset"]
        .nunique()
        .unstack("window")
        .reindex(columns=WINDOWS)
    )
    crypto_complete = primary_counts.eq(40).all(axis=1)

    paxg_finite = paxg[OUTCOMES].notna().all(axis=1)
    paxg_counts = (
        paxg.loc[paxg_finite]
        .groupby(["date", "window"])
        .size()
        .unstack("window")
        .reindex(columns=WINDOWS)
    )
    paxg_complete = paxg_counts.eq(1).all(axis=1)

    complete_dates = crypto_complete.index[
        crypto_complete & paxg_complete.reindex(crypto_complete.index, fill_value=False)
    ]
    original_dates = data["date"].nunique()
    if len(complete_dates) < 0.95 * original_dates:
        raise ValueError("Fewer than 95% of dates are composition-complete.")

    primary = primary.loc[primary["date"].isin(complete_dates)].copy()
    paxg = paxg.loc[paxg["date"].isin(complete_dates)].copy()
    return primary, paxg, complete_dates.sort_values()


# B. H3: synchronized day-block bootstrap


def h3_contrast_matrices(
    primary: pd.DataFrame,
    dates: pd.Index,
) -> tuple[list[np.ndarray], list[tuple[str, str]]]:
    assets = sorted(primary["asset"].unique())
    matrices: list[np.ndarray] = []
    labels: list[tuple[str, str]] = []

    for outcome in OUTCOMES:
        window_matrices: dict[str, pd.DataFrame] = {}
        for window in WINDOWS:
            wide = (
                primary.loc[primary["window"].eq(window)]
                .pivot(index="date", columns="asset", values=outcome)
                .reindex(index=dates, columns=assets)
            )
            if wide.isna().any().any():
                raise ValueError(f"Incomplete H3 matrix for {outcome}, {window}.")
            window_matrices[window] = wide

        for left, right in CONTRASTS:
            matrices.append(
                window_matrices[left].to_numpy(float)
                - window_matrices[right].to_numpy(float)
            )
            labels.append((outcome, f"{left} - {right}"))

    return matrices, labels


def median_over_time(sample: np.ndarray) -> np.ndarray:
    """Exact median along time axis for a draw × date × asset array."""
    n_dates = sample.shape[1]
    upper = n_dates // 2
    if n_dates % 2:
        return np.partition(sample, upper, axis=1)[:, upper, :]
    partitioned = np.partition(sample, [upper - 1, upper], axis=1)
    return 0.5 * (partitioned[:, upper - 1, :] + partitioned[:, upper, :])


def joint_h3_bootstrap(
    matrices: list[np.ndarray],
    block_length: int,
    n_boot: int,
    seed: int,
    batch_size: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute the original mean-of-asset-medians statistic in each draw."""
    n_dates, n_assets = matrices[0].shape
    if any(matrix.shape != (n_dates, n_assets) for matrix in matrices):
        raise ValueError("H3 contrast matrices do not share one date-by-asset grid.")

    observed = np.array(
        [np.median(matrix, axis=0).mean() for matrix in matrices],
        dtype=float,
    )
    draws = np.empty((n_boot, len(matrices)), dtype=float)
    rng = np.random.default_rng(seed)

    for first in range(0, n_boot, batch_size):
        last = min(first + batch_size, n_boot)
        indices = circular_indices(rng, last - first, n_dates, block_length)
        for column, matrix in enumerate(matrices):
            medians_by_asset = median_over_time(matrix[indices, :])
            draws[first:last, column] = medians_by_asset.mean(axis=1)
        if first == 0 or last == n_boot or last % (batch_size * 50) == 0:
            print(f"  H3 bootstrap: {last:,}/{n_boot:,} draws")

    return observed, draws


def summarize_joint_bootstrap(
    observed: np.ndarray,
    draws: np.ndarray,
    family_size_label: str,
) -> dict[str, np.ndarray | float]:
    errors = draws - observed[None, :]
    bootstrap_se = errors.std(axis=0, ddof=1)
    if (bootstrap_se <= 0).any():
        raise ValueError("A bootstrap standard error is zero.")

    raw_p = (1 + (np.abs(errors) >= np.abs(observed)[None, :]).sum(axis=0)) / (
        len(draws) + 1
    )
    point_low = observed - np.quantile(errors, 0.975, axis=0)
    point_high = observed - np.quantile(errors, 0.025, axis=0)

    max_t_draws = np.max(np.abs(errors / bootstrap_se[None, :]), axis=1)
    critical = float(np.quantile(max_t_draws, 0.95))
    simultaneous_low = observed - critical * bootstrap_se
    simultaneous_high = observed + critical * bootstrap_se
    observed_t = np.abs(observed / bootstrap_se)
    max_t_p = np.array(
        [(1 + np.sum(max_t_draws >= value)) / (len(draws) + 1) for value in observed_t]
    )

    return {
        "bootstrap_se": bootstrap_se,
        "raw_p": raw_p,
        "holm_p": holm_adjust(raw_p),
        "pointwise_ci_low": point_low,
        "pointwise_ci_high": point_high,
        f"simultaneous_ci_low_{family_size_label}": simultaneous_low,
        f"simultaneous_ci_high_{family_size_label}": simultaneous_high,
        f"max_t_adjusted_p_{family_size_label}": max_t_p,
        "max_t_critical_value": critical,
    }


def run_h3_audit(
    primary: pd.DataFrame,
    dates: pd.Index,
) -> pd.DataFrame:
    matrices, labels = h3_contrast_matrices(primary, dates)
    observed, draws = joint_h3_bootstrap(
        matrices,
        block_length=H3_BLOCK_DAYS,
        n_boot=N_BOOT,
        seed=SEED + 31_000,
    )
    inference = summarize_joint_bootstrap(observed, draws, "global_12")

    results = pd.DataFrame(labels, columns=["outcome", "contrast"])
    results["estimate_mean_asset_median"] = observed
    results["bootstrap_se"] = inference["bootstrap_se"]
    results["pointwise_ci_low"] = inference["pointwise_ci_low"]
    results["pointwise_ci_high"] = inference["pointwise_ci_high"]
    results["raw_day_block_p"] = inference["raw_p"]
    results["holm_p_global_12"] = inference["holm_p"]
    results["simultaneous_ci_low_global_12"] = inference[
        "simultaneous_ci_low_global_12"
    ]
    results["simultaneous_ci_high_global_12"] = inference[
        "simultaneous_ci_high_global_12"
    ]
    results["max_t_adjusted_p_global_12"] = inference["max_t_adjusted_p_global_12"]
    results["max_t_critical_value"] = inference["max_t_critical_value"]
    results["assets"] = primary["asset"].nunique()
    results["matched_days"] = len(dates)
    results["block_length_days"] = H3_BLOCK_DAYS
    results["bootstrap_draws"] = N_BOOT
    results["holm_reject_global_12"] = results["holm_p_global_12"] < 0.05
    results["simultaneous_excludes_zero_global_12"] = (
        results["simultaneous_ci_low_global_12"] > 0
    ) | (results["simultaneous_ci_high_global_12"] < 0)
    return results


def plot_h3(results: pd.DataFrame, figure_dir: Path) -> None:
    contrast_labels = {
        "W1_00_08 - W2_08_16": "00–08 minus 08–16",
        "W2_08_16 - W3_16_24": "08–16 minus 16–24",
        "W1_00_08 - W3_16_24": "00–08 minus 16–24",
    }
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2), constrained_layout=True)
    for ax, outcome in zip(axes.flat, OUTCOMES):
        part = results.loc[results["outcome"].eq(outcome)].copy()
        part["label"] = part["contrast"].map(contrast_labels)
        y = np.arange(len(part))[::-1]
        estimate = part["estimate_mean_asset_median"].to_numpy()
        low = part["simultaneous_ci_low_global_12"].to_numpy()
        high = part["simultaneous_ci_high_global_12"].to_numpy()
        ax.errorbar(
            estimate,
            y,
            xerr=np.vstack([estimate - low, high - estimate]),
            fmt="o",
            color="#17324D",
            ecolor="#4F7899",
            capsize=4,
            linewidth=1.4,
        )
        ax.axvline(0, color="#333333", linestyle="--", linewidth=0.9)
        ax.set_yticks(y)
        ax.set_yticklabels(part["label"])
        ax.set_title(OUTCOME_LABELS[outcome], fontweight="bold", color="#17324D")
        ax.set_xlabel("Mean of within-asset median differences")
        ax.grid(axis="x", color="#D9E1E6", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Global clock under synchronized day-block inference\n"
        "95% simultaneous intervals across all 12 contrasts",
        fontsize=14,
        fontweight="bold",
    )
    save_figure(fig, figure_dir, "final_audit_fig_h3_synchronized_day_blocks")
    plt.show()


# C. PAXG-versus-sector block-length sensitivity


def build_paxg_sector_differences(
    primary: pd.DataFrame,
    paxg: pd.DataFrame,
    dates: pd.Index,
) -> tuple[pd.DataFrame, pd.Series]:
    observed_sectors = set(primary["dacs_sector"].dropna().unique())
    if observed_sectors != set(SECTORS):
        raise ValueError(f"Unexpected sectors: {sorted(observed_sectors)}")

    sector_sizes = (
        primary[["dacs_sector", "asset"]]
        .drop_duplicates()
        .groupby("dacs_sector")["asset"]
        .nunique()
        .reindex(SECTORS)
    )
    sector_medians = (
        primary.groupby(["date", "window", "dacs_sector"], observed=True)[OUTCOMES]
        .median()
        .reset_index()
    )
    paxg_values = paxg[["date", "window", *OUTCOMES]].copy()
    paired = sector_medians.merge(
        paxg_values,
        on=["date", "window"],
        suffixes=("_sector", "_paxg"),
        validate="many_to_one",
    )

    rows = []
    for outcome in OUTCOMES:
        part = paired[
            [
                "date",
                "window",
                "dacs_sector",
                f"{outcome}_sector",
                f"{outcome}_paxg",
            ]
        ].copy()
        part.columns = ["date", "window", "sector", "sector_median", "paxg_value"]
        part["outcome"] = outcome
        part["difference"] = part["paxg_value"] - part["sector_median"]
        rows.append(part)

    differences = pd.concat(rows, ignore_index=True)
    expected = len(dates) * len(WINDOWS) * len(SECTORS) * len(OUTCOMES)
    if len(differences) != expected or differences["difference"].isna().any():
        raise ValueError(
            f"PAXG comparison grid has {len(differences):,}; expected {expected:,}."
        )
    return differences, sector_sizes


def run_paxg_sensitivity(
    differences: pd.DataFrame,
    sector_sizes: pd.Series,
) -> pd.DataFrame:
    wide = differences.pivot(
        index="date",
        columns=["outcome", "window", "sector"],
        values="difference",
    ).sort_index()
    columns = pd.MultiIndex.from_product(
        [OUTCOMES, WINDOWS, SECTORS],
        names=["outcome", "window", "sector"],
    )
    wide = wide.reindex(columns=columns)
    if wide.isna().any().any():
        raise ValueError("PAXG date-by-comparison matrix is incomplete.")

    values = wide.to_numpy(float)
    estimates = values.mean(axis=0)
    rows = []
    for block in PAXG_BLOCK_DAYS:
        print(f"  PAXG sensitivity: {block}-day blocks")
        null_draws = circular_block_null_means(
            values,
            block_length=block,
            n_boot=N_BOOT,
            seed=SEED + 41_000 + block,
        )
        bootstrap_se = null_draws.std(axis=0, ddof=1)
        raw_p = (1 + (np.abs(null_draws) >= np.abs(estimates)[None, :]).sum(axis=0)) / (
            N_BOOT + 1
        )
        max_t = np.max(np.abs(null_draws / bootstrap_se[None, :]), axis=1)
        critical = float(np.quantile(max_t, 0.95))
        low = estimates - critical * bootstrap_se
        high = estimates + critical * bootstrap_se
        max_t_p = np.array(
            [
                (1 + np.sum(max_t >= abs(estimate / se))) / (N_BOOT + 1)
                for estimate, se in zip(estimates, bootstrap_se)
            ]
        )

        block_result = pd.DataFrame(
            list(wide.columns),
            columns=["outcome", "window", "sector"],
        )
        block_result["estimate"] = estimates
        block_result["bootstrap_se"] = bootstrap_se
        block_result["raw_block_p"] = raw_p
        block_result["holm_p_global_60"] = holm_adjust(raw_p)
        block_result["simultaneous_ci_low_global_60"] = low
        block_result["simultaneous_ci_high_global_60"] = high
        block_result["max_t_adjusted_p_global_60"] = max_t_p
        block_result["max_t_critical_value"] = critical
        block_result["block_length_days"] = block
        block_result["bootstrap_draws"] = N_BOOT
        block_result["paired_days"] = len(wide)
        block_result["sector_assets"] = (
            block_result["sector"].map(sector_sizes).astype(int)
        )
        block_result["holm_reject_global_60"] = block_result["holm_p_global_60"] < 0.05
        block_result["simultaneous_excludes_zero_global_60"] = (
            block_result["simultaneous_ci_low_global_60"] > 0
        ) | (block_result["simultaneous_ci_high_global_60"] < 0)
        rows.append(block_result)

    return pd.concat(rows, ignore_index=True)


def summarize_paxg_sensitivity(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (block, outcome), group in results.groupby(["block_length_days", "outcome"]):
        positive = group["estimate"] > 0
        distance_from_zero = np.where(
            positive,
            group["simultaneous_ci_low_global_60"],
            -group["simultaneous_ci_high_global_60"],
        )
        rows.append(
            {
                "block_length_days": block,
                "outcome": outcome,
                "comparisons": len(group),
                "holm_rejections_global_60": int(group["holm_reject_global_60"].sum()),
                "simultaneous_intervals_excluding_zero_global_60": int(
                    group["simultaneous_excludes_zero_global_60"].sum()
                ),
                "minimum_simultaneous_distance_from_zero": float(
                    distance_from_zero.min()
                ),
                "maximum_holm_p_global_60": float(group["holm_p_global_60"].max()),
                "maximum_max_t_adjusted_p_global_60": float(
                    group["max_t_adjusted_p_global_60"].max()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(["outcome", "block_length_days"])


def plot_paxg_sensitivity(summary: pd.DataFrame, figure_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8), constrained_layout=True)
    for ax, outcome, color in zip(axes.flat, OUTCOMES, COLORS):
        part = summary.loc[summary["outcome"].eq(outcome)].sort_values(
            "block_length_days"
        )
        ax.plot(
            part["block_length_days"],
            part["minimum_simultaneous_distance_from_zero"],
            marker="o",
            color=color,
            linewidth=1.6,
        )
        ax.axhline(0, color="#333333", linestyle="--", linewidth=0.9)
        ax.set_title(OUTCOME_LABELS[outcome], fontweight="bold", color="#17324D")
        ax.set_xticks(PAXG_BLOCK_DAYS)
        ax.grid(axis="y", color="#D9E1E6", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Circular block length (days)", fontsize=11)
    fig.supylabel("Smallest simultaneous margin", fontsize=11)
    fig.suptitle(
        "PAXG-sector result across block-length choices\n"
        "Positive values mean all 15 outcome-specific intervals exclude zero",
        fontsize=14,
        fontweight="bold",
    )
    save_figure(fig, figure_dir, "final_audit_fig_paxg_block_sensitivity")
    plt.show()


# Run once and save clean outputs


def main() -> None:
    project_root = WORKSPACE
    panel_path = PROCESSED / "window_panel_confirmatory_fixed.parquet"
    dispersion_path = TABLES / "monthly_fixed_panel_dispersion.csv"
    if not dispersion_path.is_file():
        dispersion_path = REPOSITORY / "results" / "monthly_fixed_panel_dispersion.csv"
    tables_dir = project_root / "03_outputs/tables"
    figures_dir = project_root / "03_outputs/figures"
    reports_dir = project_root / "03_outputs/reports"
    for directory in [tables_dir, figures_dir, reports_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    panel_columns = [
        "asset",
        "date",
        "window",
        "dacs_sector",
        "analysis_role",
        *OUTCOMES,
    ]
    panel = pd.read_parquet(panel_path, columns=panel_columns)
    dispersion = pd.read_csv(dispersion_path)
    primary, paxg, complete_dates = prepare_daily_panel(panel)

    print("\nA/3 — H2 HAC-lag sensitivity")
    h2 = run_h2_hac_sensitivity(dispersion)
    h2.to_csv(tables_dir / "final_audit_table_h2_hac_lag_sensitivity.csv", index=False)
    plot_h2(h2, figures_dir)

    print("\nB/3 — H3 synchronized day-block bootstrap")
    h3 = run_h3_audit(primary, complete_dates)
    h3.to_csv(
        tables_dir / "final_audit_table_h3_synchronized_day_blocks.csv", index=False
    )
    plot_h3(h3, figures_dir)

    print("\nC/3 — PAXG-sector block-length sensitivity")
    differences, sector_sizes = build_paxg_sector_differences(
        primary,
        paxg,
        complete_dates,
    )
    paxg_sensitivity = run_paxg_sensitivity(differences, sector_sizes)
    paxg_summary = summarize_paxg_sensitivity(paxg_sensitivity)
    paxg_sensitivity.to_csv(
        tables_dir / "final_audit_table_paxg_block_sensitivity.csv",
        index=False,
    )
    paxg_summary.to_csv(
        tables_dir / "final_audit_table_paxg_block_sensitivity_summary.csv",
        index=False,
    )
    plot_paxg_sensitivity(paxg_summary, figures_dir)

    zrs_h2 = h2.loc[h2["outcome"].eq("Zero_Return_Share")]
    h2_divergent_lags = int((zrs_h2["two_sided_direction"] == "divergence").sum())
    h3_holm_rejections = int(h3["holm_reject_global_12"].sum())
    h3_simultaneous_rejections = int(h3["simultaneous_excludes_zero_global_12"].sum())
    audit_summary = pd.DataFrame(
        [
            {
                "audit": "H2_HAC_lag_sensitivity",
                "specifications": len(HAC_LAGS_MONTHS),
                "status": (
                    "stable_direction_threshold_sensitive_at_12_months"
                    if h2_divergent_lags == 3
                    else "stable_across_all_lags"
                    if h2_divergent_lags == 4
                    else "sensitive"
                ),
                "result": (
                    f"Zero-Return Share divergence at "
                    f"{h2_divergent_lags}/{len(zrs_h2)} HAC lags"
                ),
            },
            {
                "audit": "H3_synchronized_day_blocks",
                "specifications": len(h3),
                "status": (
                    "qualified_support_after_joint_dependence_control"
                    if h3_holm_rejections >= 8
                    else "sensitive"
                ),
                "result": (
                    f"{h3_holm_rejections}/{len(h3)} Holm rejections; "
                    f"{h3_simultaneous_rejections}/{len(h3)} "
                    "global simultaneous intervals exclude zero"
                ),
            },
            {
                "audit": "PAXG_block_length_sensitivity",
                "specifications": len(PAXG_BLOCK_DAYS),
                "status": (
                    "robust_across_all_block_lengths"
                    if paxg_sensitivity["simultaneous_excludes_zero_global_60"].all()
                    else "sensitive"
                ),
                "result": (
                    f"{int(paxg_sensitivity['simultaneous_excludes_zero_global_60'].sum())}/"
                    f"{len(paxg_sensitivity)} simultaneous intervals exclude zero"
                ),
            },
        ]
    )
    audit_summary.to_csv(
        reports_dir / "final_statistical_audit_summary.csv",
        index=False,
    )

    print(audit_summary.to_string(index=False))


if __name__ == "__main__":
    main()
