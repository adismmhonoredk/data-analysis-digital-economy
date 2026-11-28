"""Within-sector convergence across the fixed 60-month panel."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import theilslopes
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from .settings import PROCESSED, TABLES, WORKSPACE, OUTCOMES


# ---------------------------------------------------------------------
# Frozen settings
# ---------------------------------------------------------------------

PRIMARY_HAC_LAG = 6
HAC_LAGS = [3, 6, 9, 12]


OUTCOME_LABELS = {
    "Noise_Gap": "Noise Gap",
    "Norm_ACV1": "Normalized ACV(1)",
    "Signature_Area": "Signature Area",
    "Zero_Return_Share": "Zero-Return Share",
}

SECTORS = [
    "Computing",
    "Culture & Entertainment",
    "Currency",
    "Decentralized Finance",
    "Smart Contract Platform",
]


def mad(values):
    x = pd.Series(values).dropna().astype(float).to_numpy()
    med = np.median(x)
    return float(np.median(np.abs(x - med)))


def holm(values):
    return multipletests(np.asarray(values, dtype=float), method="holm")[1]


def hac_trend(series, maxlags=6):
    """
    D_t = alpha + beta*t + u_t
    Convergence alternative: beta < 0.
    """
    y = pd.Series(series).dropna().astype(float).reset_index(drop=True)
    t = np.arange(len(y), dtype=float)

    fit = sm.OLS(
        y.to_numpy(),
        sm.add_constant(t),
    ).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": int(maxlags)},
        use_t=True,
    )

    t_value = float(fit.tvalues[1])
    df = float(fit.df_resid)
    ci = np.asarray(fit.conf_int(), dtype=float)[1]

    return {
        "slope_per_month": float(fit.params[1]),
        "hac_se": float(fit.bse[1]),
        "t_value": t_value,
        "p_convergence_raw": float(stats.t.cdf(t_value, df=df)),
        "p_two_sided_raw": float(fit.pvalues[1]),
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
        "n_months": int(len(y)),
    }


def robust_slope(series):
    y = pd.Series(series).dropna().astype(float).reset_index(drop=True).to_numpy()
    t = np.arange(len(y), dtype=float)
    ts = theilslopes(y, t, alpha=0.95)
    return {
        "theil_sen_slope": float(ts.slope),
        "theil_sen_low": float(ts.low_slope),
        "theil_sen_high": float(ts.high_slope),
    }


def safe_stem(text):
    return text.lower().replace("&", "and").replace(" ", "_").replace("/", "_")


# ---------------------------------------------------------------------
def prepare_sector_panel(panel):
    """Center each asset on its own sector in each month, then measure dispersion."""
    panel = panel.loc[panel["analysis_role"].eq("primary_sector_asset")].copy()
    keys = ["dacs_sector", "year_month"]
    if (
        panel.duplicated(["asset", "year_month"]).any()
        or panel[OUTCOMES].isna().any().any()
    ):
        raise ValueError("Expected unique, complete primary asset-month observations")
    long = panel.melt(
        id_vars=["asset", *keys],
        value_vars=OUTCOMES,
        var_name="outcome",
        value_name="asset_value",
    )
    grouped = long.groupby([*keys, "outcome"])["asset_value"]
    long["sector_month_median"] = grouped.transform("median")
    long["abs_distance_to_own_sector_median"] = (
        long["asset_value"] - long["sector_month_median"]
    ).abs()
    by_sector = panel.groupby(keys)
    monthly = by_sector["asset"].nunique().rename("assets").to_frame()
    for outcome in OUTCOMES:
        monthly[f"MAD_{outcome}"] = by_sector[outcome].agg(mad)
        monthly[f"IQR_{outcome}"] = by_sector[outcome].quantile(0.75) - by_sector[
            outcome
        ].quantile(0.25)
    return long, monthly.reset_index().rename(columns={"dacs_sector": "sector"})


def main():
    figures = WORKSPACE / "03_outputs" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(PROCESSED / "asset_month_panel_fixed.parquet")
    dist, sector_month = prepare_sector_panel(panel)
    required_dist = {
        "asset",
        "dacs_sector",
        "year_month",
        "outcome",
        "asset_value",
        "sector_month_median",
        "abs_distance_to_own_sector_median",
    }
    missing = sorted(required_dist - set(dist.columns))
    if missing:
        raise ValueError(f"Distance file missing columns: {missing}")

    required_mad = {"sector", "year_month", "assets"}
    for outcome in OUTCOMES:
        required_mad.add(f"MAD_{outcome}")
        required_mad.add(f"IQR_{outcome}")

    missing = sorted(required_mad - set(sector_month.columns))
    if missing:
        raise ValueError(f"Monthly MAD file missing columns: {missing}")

    if len(dist) != 40 * 60 * 4:
        raise ValueError(
            f"Expected 9,600 asset-month-outcome rows; found {len(dist):,}."
        )

    if len(sector_month) != 5 * 60:
        raise ValueError(
            f"Expected 300 sector-month rows; found {len(sector_month):,}."
        )

    if set(dist["dacs_sector"].unique()) != set(SECTORS):
        raise ValueError("Unexpected sector labels in asset-distance file.")

    if set(sector_month["sector"].unique()) != set(SECTORS):
        raise ValueError("Unexpected sector labels in monthly-MAD file.")

    months = sorted(sector_month["year_month"].astype(str).unique())
    if len(months) != 60:
        raise ValueError(f"Expected 60 months; found {len(months)}.")

    # Reconstruct every saved monthly MAD from the asset-level distances.
    reconstructed = dist.groupby(
        ["dacs_sector", "year_month", "outcome"],
        as_index=False,
    )["abs_distance_to_own_sector_median"].median()

    reconstructed_wide = reconstructed.pivot(
        index=["dacs_sector", "year_month"],
        columns="outcome",
        values="abs_distance_to_own_sector_median",
    ).reset_index()

    audit = sector_month.merge(
        reconstructed_wide,
        left_on=["sector", "year_month"],
        right_on=["dacs_sector", "year_month"],
        how="left",
        validate="one_to_one",
    )

    for outcome in OUTCOMES:
        err = (
            (audit[f"MAD_{outcome}"].astype(float) - audit[outcome].astype(float))
            .abs()
            .max()
        )

        if err > 1e-12:
            raise AssertionError(
                f"MAD reconstruction failed for {outcome}: max error={err}"
            )

    sector_sizes = (
        dist[["asset", "dacs_sector"]]
        .drop_duplicates()
        .groupby("dacs_sector")["asset"]
        .nunique()
        .reindex(SECTORS)
    )

    print("Validation passed: all monthly sector MADs reconstruct exactly.")
    print("\nFive sector sizes:")
    print(sector_sizes.to_string())

    # ---------------------------------------------------------------------
    # 2. Main sector-specific HAC trends + HAC sensitivity
    # ---------------------------------------------------------------------

    rows = []

    for lag in HAC_LAGS:
        for sector in SECTORS:
            g = (
                sector_month.loc[sector_month["sector"].eq(sector)]
                .sort_values("year_month")
                .reset_index(drop=True)
            )

            if len(g) != 60:
                raise ValueError(f"{sector}: expected 60 months; found {len(g)}.")

            for outcome in OUTCOMES:
                rows.append(
                    {
                        "sector": sector,
                        "assets": int(g["assets"].iloc[0]),
                        "outcome": outcome,
                        "hac_lag_months": lag,
                        **hac_trend(
                            g[f"MAD_{outcome}"],
                            maxlags=lag,
                        ),
                        **robust_slope(
                            g[f"MAD_{outcome}"],
                        ),
                    }
                )

    results = pd.DataFrame(rows)

    # Primary family: the 4 pre-defined outcomes within each sector.
    results["holm4_p_convergence"] = np.nan
    results["holm4_p_two_sided"] = np.nan

    for (lag, sector), idx in results.groupby(
        ["hac_lag_months", "sector"]
    ).groups.items():
        idx = list(idx)

        results.loc[idx, "holm4_p_convergence"] = holm(
            results.loc[idx, "p_convergence_raw"]
        )

        results.loc[idx, "holm4_p_two_sided"] = holm(
            results.loc[idx, "p_two_sided_raw"]
        )

    primary = (
        results.loc[results["hac_lag_months"].eq(PRIMARY_HAC_LAG)]
        .copy()
        .reset_index(drop=True)
    )

    primary["trend_direction"] = np.where(
        primary["slope_per_month"] < 0,
        "convergence direction",
        "divergence direction",
    )

    primary["theil_sen_direction"] = np.where(
        primary["theil_sen_slope"] < 0,
        "convergence direction",
        "divergence direction",
    )

    primary["holm4_convergence_5pct"] = np.where(
        primary["holm4_p_convergence"] < 0.05,
        "YES",
        "NO",
    )

    # ---------------------------------------------------------------------
    # 3. Five 12-month analysis-year summaries (descriptive, not tests)
    # ---------------------------------------------------------------------
    #
    # Y1 = Jul-2021 ... Jun-2022
    # Y2 = Jul-2022 ... Jun-2023
    # ...
    # Y5 = Jul-2025 ... Jun-2026

    month_to_analysis_year = {month: 1 + i // 12 for i, month in enumerate(months)}

    yearly = sector_month.copy()
    yearly["analysis_year"] = yearly["year_month"].map(month_to_analysis_year)

    year_rows = []

    for sector in SECTORS:
        for outcome in OUTCOMES:
            for analysis_year, g in yearly.loc[yearly["sector"].eq(sector)].groupby(
                "analysis_year"
            ):
                year_rows.append(
                    {
                        "sector": sector,
                        "outcome": outcome,
                        "analysis_year": int(analysis_year),
                        "annual_median_monthly_MAD": float(
                            g[f"MAD_{outcome}"].median()
                        ),
                        "annual_mean_monthly_MAD": float(g[f"MAD_{outcome}"].mean()),
                    }
                )

    analysis_year_summary = pd.DataFrame(year_rows)

    # ---------------------------------------------------------------------
    # 4. Asset-level trend in distance from OWN sector median (descriptive)
    # ---------------------------------------------------------------------

    asset_rows = []

    for (sector, outcome, asset), g in dist.groupby(
        ["dacs_sector", "outcome", "asset"]
    ):
        g = g.sort_values("year_month")
        y = g["abs_distance_to_own_sector_median"].astype(float)

        trend = hac_trend(
            y,
            maxlags=PRIMARY_HAC_LAG,
        )
        robust = robust_slope(y)

        asset_rows.append(
            {
                "sector": sector,
                "outcome": outcome,
                "asset": asset,
                **trend,
                **robust,
            }
        )

    asset_trends = pd.DataFrame(asset_rows)

    asset_direction_summary = (
        asset_trends.assign(
            closer=np.where(
                asset_trends["slope_per_month"] < 0,
                1,
                0,
            ),
            farther=np.where(
                asset_trends["slope_per_month"] > 0,
                1,
                0,
            ),
        )
        .groupby(
            ["sector", "outcome"],
            as_index=False,
        )[["closer", "farther"]]
        .sum()
    )

    # ---------------------------------------------------------------------
    # 5. Currency leave-one-out robustness
    # ---------------------------------------------------------------------
    #
    # Recompute Currency's monthly MAD after excluding one member at a time.
    # This checks whether BTC or another single Currency asset mechanically creates
    # the convergence direction.

    currency_assets = sorted(
        dist.loc[
            dist["dacs_sector"].eq("Currency"),
            "asset",
        ].unique()
    )

    def monthly_mad_excluding_asset(sector, outcome, excluded_asset):
        x = dist.loc[
            dist["dacs_sector"].eq(sector)
            & dist["outcome"].eq(outcome)
            & ~dist["asset"].eq(excluded_asset)
        ].copy()

        out = x.groupby(
            "year_month",
            as_index=False,
        )["asset_value"].agg(list)

        out["mad"] = out["asset_value"].apply(mad)

        return out.sort_values("year_month")["mad"].reset_index(drop=True)

    currency_loo_rows = []

    for excluded in currency_assets:
        tmp_rows = []

        for outcome in OUTCOMES:
            series = monthly_mad_excluding_asset(
                "Currency",
                outcome,
                excluded,
            )

            tmp_rows.append(
                {
                    "excluded_asset": excluded,
                    "outcome": outcome,
                    **hac_trend(
                        series,
                        maxlags=PRIMARY_HAC_LAG,
                    ),
                    **robust_slope(series),
                }
            )

        tmp = pd.DataFrame(tmp_rows)
        tmp["holm4_p_convergence"] = holm(tmp["p_convergence_raw"])

        currency_loo_rows.append(tmp)

    currency_loo = pd.concat(
        currency_loo_rows,
        ignore_index=True,
    )

    # ---------------------------------------------------------------------
    # 6. Exploratory BTC and ETH reference diagnostics
    # ---------------------------------------------------------------------
    #
    # Not part of the formal H2.
    # Currency: do XRP/LTC/BCH/XLM collectively move closer to BTC in market quality?
    # Smart Contract Platform: do other platforms collectively move closer to ETH?
    #
    # This is useful for economic interpretation only.

    def reference_distance_series(sector, reference_asset, outcome):
        x = (
            dist.loc[
                dist["dacs_sector"].eq(sector) & dist["outcome"].eq(outcome),
                ["year_month", "asset", "asset_value"],
            ]
            .pivot(
                index="year_month",
                columns="asset",
                values="asset_value",
            )
            .sort_index()
        )

        if reference_asset not in x.columns:
            raise ValueError(f"{reference_asset} not found in {sector}.")

        other_assets = [c for c in x.columns if c != reference_asset]

        return (
            x[other_assets]
            .sub(
                x[reference_asset],
                axis=0,
            )
            .abs()
            .median(axis=1)
            .reset_index(drop=True)
        )

    reference_rows = []

    for sector, reference_asset in [
        ("Currency", "BTC"),
        ("Smart Contract Platform", "ETH"),
    ]:
        tmp_rows = []

        for outcome in OUTCOMES:
            series = reference_distance_series(
                sector,
                reference_asset,
                outcome,
            )

            tmp_rows.append(
                {
                    "sector": sector,
                    "reference_asset": reference_asset,
                    "outcome": outcome,
                    **hac_trend(
                        series,
                        maxlags=PRIMARY_HAC_LAG,
                    ),
                    **robust_slope(series),
                }
            )

        tmp = pd.DataFrame(tmp_rows)
        tmp["holm4_p_convergence_exploratory"] = holm(tmp["p_convergence_raw"])

        reference_rows.append(tmp)

    reference_diagnostics = pd.concat(
        reference_rows,
        ignore_index=True,
    )

    # ---------------------------------------------------------------------
    # 7. Cleaner five sector-specific figures
    # ---------------------------------------------------------------------
    #
    # No asset spaghetti.
    # Each sector gets ONE separate figure with four panels.
    # Each panel shows:
    #   monthly within-sector MAD
    #   6-month rolling median
    #   linear trend
    #
    # The 5 annual summary values are printed in the output table and saved separately.

    plot_df = sector_month.copy()
    plot_df["date"] = pd.to_datetime(plot_df["year_month"].astype(str) + "-01")

    for sector in SECTORS:
        g = (
            plot_df.loc[plot_df["sector"].eq(sector)]
            .sort_values("date")
            .reset_index(drop=True)
        )

        fig, axes = plt.subplots(
            2,
            2,
            figsize=(11.5, 7.4),
            sharex=True,
        )

        for ax, outcome in zip(
            axes.ravel(),
            OUTCOMES,
        ):
            y = g[f"MAD_{outcome}"].astype(float)
            t = np.arange(len(y), dtype=float)

            rolling = y.rolling(
                window=6,
                center=True,
                min_periods=3,
            ).median()

            coef = np.polyfit(
                t,
                y.to_numpy(),
                1,
            )

            fitted = coef[0] * t + coef[1]

            ax.plot(
                g["date"],
                y,
                linewidth=0.9,
                alpha=0.45,
                label="Monthly MAD",
            )

            ax.plot(
                g["date"],
                rolling,
                linewidth=2.2,
                label="6-month rolling median",
            )

            ax.plot(
                g["date"],
                fitted,
                linewidth=1.3,
                linestyle="--",
                label="Linear trend",
            )

            row = primary.loc[
                primary["sector"].eq(sector) & primary["outcome"].eq(outcome)
            ].iloc[0]

            ax.set_title(
                f"{OUTCOME_LABELS[outcome]}\n"
                f"slope {row['slope_per_month']:+.5f}; "
                f"Holm p={row['holm4_p_convergence']:.3f}"
            )

            ax.set_ylabel("Within-sector MAD")
            ax.grid(alpha=0.18)
            ax.spines[["top", "right"]].set_visible(False)

        axes[0, 0].legend(
            frameon=False,
            fontsize=8,
        )

        fig.suptitle(
            f"Within-sector market-quality dispersion: {sector}",
            fontsize=14,
        )

        fig.tight_layout(rect=[0, 0, 1, 0.95])

        stem = "final_simple_within_sector_" + safe_stem(sector)

        fig.savefig(
            figures / f"{stem}.pdf",
            bbox_inches="tight",
        )

        fig.savefig(
            figures / f"{stem}.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

    # ---------------------------------------------------------------------
    # 8. Save outputs
    # ---------------------------------------------------------------------

    primary.to_csv(
        TABLES / "final_h2_sector_trends.csv",
        index=False,
    )

    results.to_csv(
        TABLES / "final_h2_hac_sensitivity.csv",
        index=False,
    )

    analysis_year_summary.to_csv(
        TABLES / "final_h2_analysis_year_summary.csv",
        index=False,
    )

    asset_trends.to_csv(
        TABLES / "final_h2_asset_distance_trends.csv",
        index=False,
    )

    asset_direction_summary.to_csv(
        TABLES / "final_h2_asset_direction_summary.csv",
        index=False,
    )

    currency_loo.to_csv(
        TABLES / "final_currency_leave_one_out.csv",
        index=False,
    )

    reference_diagnostics.to_csv(
        TABLES / "final_btc_eth_reference_diagnostics_exploratory.csv",
        index=False,
    )

    # ---------------------------------------------------------------------


if __name__ == "__main__":
    main()
