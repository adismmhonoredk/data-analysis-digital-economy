"""Measurement, sector permutation and matched FOMC results from processed panels."""

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from .settings import PROCESSED, SEED, OUTCOMES, TABLES


def sector_permutation_test(asset_values, n_perm=9999, seed=SEED):
    frame = asset_values.dropna(subset=["dacs_sector", "value"]).copy()
    codes, _ = pd.factorize(frame["dacs_sector"], sort=True)
    values = frame["value"].to_numpy(float)
    counts = np.bincount(codes)
    overall = values.mean()
    ss_total = np.sum((values - overall) ** 2)

    def fast_eta(y):
        means = np.bincount(codes, weights=y) / counts
        return (
            np.sum(counts * (means - overall) ** 2) / ss_total if ss_total > 0 else 0.0
        )

    observed = fast_eta(values)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_perm):
        exceed += fast_eta(rng.permutation(values)) >= observed
    return observed, (1 + exceed) / (n_perm + 1)


def sign_flip_test(values, n_perm=19999, seed=SEED):
    values = pd.Series(values).dropna().to_numpy(float)
    if not len(values):
        return np.nan, np.nan
    observed = values.mean()
    rng = np.random.default_rng(seed)
    exceed = 0
    remaining = n_perm
    while remaining:
        batch = min(2000, remaining)
        signs = rng.choice([-1.0, 1.0], size=(batch, len(values)))
        draws = (signs * values).mean(axis=1)
        exceed += np.sum(np.abs(draws) >= abs(observed))
        remaining -= batch
    return observed, (1 + exceed) / (n_perm + 1)


def estimator_disagreement(primary_month):
    estimates = primary_month[
        ["asset", "dacs_sector", "RV_1m", "RV_5m", "HL_AC1", "Parzen_RK"]
    ].copy()
    for name, column in [("RV_1m", "RV_1m"), ("RV_5m", "RV_5m"), ("HL_AC1", "HL_AC1")]:
        estimates[f"AbsLogDev_{name}"] = np.abs(
            np.log(estimates[column] / estimates["Parzen_RK"])
        )
    estimator_table = (
        estimates.groupby(["asset", "dacs_sector"], as_index=False)[
            ["AbsLogDev_RV_1m", "AbsLogDev_RV_5m", "AbsLogDev_HL_AC1"]
        ]
        .median()
        .sort_values("AbsLogDev_RV_1m")
    )
    return estimator_table


def sector_permutation(primary_month):
    h1_rows = []
    h1_work = primary_month.copy()
    for outcome_index, outcome in enumerate(OUTCOMES):
        h1_work[f"dm_{outcome}"] = h1_work[outcome] - h1_work.groupby("year_month")[
            outcome
        ].transform("median")
        asset_values = (
            h1_work.groupby(["asset", "dacs_sector"], as_index=False)[f"dm_{outcome}"]
            .median()
            .rename(columns={f"dm_{outcome}": "value"})
        )
        eta2, p_value = sector_permutation_test(asset_values, seed=SEED + outcome_index)
        h1_rows.append(
            {
                "outcome": outcome,
                "eta_squared": eta2,
                "permutation_p": p_value,
                "assets": asset_values["asset"].nunique(),
            }
        )
    h1_results = pd.DataFrame(h1_rows)
    h1_results["holm_p"] = multipletests(h1_results["permutation_p"], method="holm")[1]
    h1_results["decision_5pct"] = np.where(
        h1_results["holm_p"].lt(0.05),
        "reject_equal_sector_fingerprints",
        "do_not_reject",
    )
    return h1_results


def event_results(fomc_hourly):
    fomc_rows = []
    for outcome_index, outcome in enumerate(OUTCOMES):
        controls = (
            fomc_hourly.query("kind == 'control'")
            .groupby(["event_id", "asset"])[outcome]
            .median()
            .rename("control")
            .reset_index()
        )
        events_observed = fomc_hourly.query("kind == 'event'")[
            ["event_id", "asset", outcome]
        ].rename(columns={outcome: "event"})
        paired = events_observed.merge(
            controls, on=["event_id", "asset"], how="inner", validate="one_to_one"
        )
        paired["difference"] = paired["event"] - paired["control"]

        for asset_index, (asset, group) in enumerate(
            paired.groupby("asset", observed=True)
        ):
            estimate, p_value = sign_flip_test(
                group["difference"],
                seed=SEED + 2000 + 10 * outcome_index + asset_index,
            )
            fomc_rows.append(
                {
                    "outcome": outcome,
                    "asset": asset,
                    "event_minus_control_mean": estimate,
                    "median_event_difference": group["difference"].median(),
                    "sign_flip_p": p_value,
                    "events": len(group),
                }
            )

    fomc_results = pd.DataFrame(fomc_rows)
    fomc_results["holm_p"] = multipletests(fomc_results["sign_flip_p"], method="holm")[
        1
    ]
    outcome_order = ["Noise_Gap", "Norm_ACV1", "Signature_Area", "Zero_Return_Share"]
    asset_order = ["BTC", "ETH"]
    fomc_results["outcome"] = pd.Categorical(
        fomc_results["outcome"], categories=outcome_order, ordered=True
    )
    fomc_results["asset"] = pd.Categorical(
        fomc_results["asset"], categories=asset_order, ordered=True
    )
    fomc_results = fomc_results.sort_values(["outcome", "asset"]).reset_index(drop=True)
    # Restore ordinary strings so downstream ledger concatenation is type-stable.
    fomc_results["outcome"] = fomc_results["outcome"].astype(str)
    fomc_results["asset"] = fomc_results["asset"].astype(str)
    return fomc_results


def main():
    panel = pd.read_parquet(PROCESSED / "asset_month_panel_fixed.parquet")
    primary = panel.loc[panel["analysis_role"].eq("primary_sector_asset")]
    events = pd.read_parquet(PROCESSED / "fomc_hourly_panel.parquet")
    TABLES.mkdir(parents=True, exist_ok=True)
    for filename, frame in [
        ("table_18_3_estimator_disagreement.csv", estimator_disagreement(primary)),
        ("table_19_2_h1_sector_permutation.csv", sector_permutation(primary)),
        ("table_22_2_fomc_hourly_results.csv", event_results(events)),
    ]:
        frame.to_csv(TABLES / filename, index=False)
        print(f"{filename}: {len(frame)} rows")


if __name__ == "__main__":
    main()
