"""Realized-variance estimators on buffered, equally spaced log prices."""

import numpy as np
import pandas as pd
from .settings import SIGNATURE_INTERVALS, ACV_LAGS, NOISE_SPACING

BUFFER_MINUTES = 30


def exact_log_price_grid(df, start_utc, target_minutes):
    start_utc = pd.Timestamp(start_utc)
    start_utc = (
        start_utc.tz_localize("UTC")
        if start_utc.tzinfo is None
        else start_utc.tz_convert("UTC")
    )
    first = start_utc - pd.Timedelta(minutes=BUFFER_MINUTES)
    expected = pd.date_range(
        first, periods=BUFFER_MINUTES + target_minutes, freq="min", tz="UTC"
    )
    block = df.loc[
        df["open_utc"].between(expected[0], expected[-1]), ["open_utc", "close"]
    ].copy()
    duplicated = block["open_utc"].duplicated(keep=False)
    block = block.loc[~duplicated].set_index("open_utc").reindex(expected)
    prices = block["close"].to_numpy(float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("incomplete, duplicated, or nonpositive minute grid")
    return np.log(prices)


def interval_returns(log_prices, target_minutes, interval, offset=0):
    if interval <= 0 or target_minutes % interval:
        raise ValueError("interval must divide the target horizon")
    if not 0 <= offset < interval:
        raise ValueError("offset must be in [0, interval)")
    if len(log_prices) != BUFFER_MINUTES + target_minutes:
        raise ValueError("log-price array has the wrong target/buffer length")
    index = (
        BUFFER_MINUTES
        - 1
        - offset
        + np.arange(target_minutes // interval + 1) * interval
    )
    return np.diff(np.asarray(log_prices, dtype=float)[index])


def realized_variance(log_prices, target_minutes, interval=1, offset=0):
    r = interval_returns(log_prices, target_minutes, interval, offset)
    return float(r @ r)


def offset_averaged_rv(log_prices, target_minutes, interval):
    values = np.array(
        [
            realized_variance(log_prices, target_minutes, interval, o)
            for o in range(interval)
        ],
        dtype=float,
    )
    return {
        "mean": float(values.mean()),
        "min": float(values.min()),
        "max": float(values.max()),
        "offset_values": values,
    }


def realized_autocovariance(returns, lag):
    returns = np.asarray(returns, dtype=float)
    if lag < 0 or lag >= len(returns):
        raise ValueError("lag must be nonnegative and shorter than returns")
    return (
        float(returns @ returns) if lag == 0 else float(returns[lag:] @ returns[:-lag])
    )


def hansen_lunde_ac1(log_prices, target_minutes):
    r = interval_returns(log_prices, target_minutes, 1, 0)
    return realized_autocovariance(r, 0) + 2.0 * realized_autocovariance(r, 1)


def parzen_weight(x):
    x = abs(float(x))
    if x <= 0.5:
        return 1 - 6 * x**2 + 6 * x**3
    if x <= 1:
        return 2 * (1 - x) ** 3
    return 0.0


def feasible_parzen_bandwidth(log_prices, target_minutes, noise_spacing=2):
    n = target_minutes
    sparse_iv = offset_averaged_rv(log_prices, target_minutes, 20)["mean"]
    omega_estimates = []
    for offset in range(noise_spacing):
        r = interval_returns(log_prices, target_minutes, noise_spacing, offset)
        nonzero = np.count_nonzero(r)
        if nonzero:
            omega_estimates.append(float(r @ r) / (2.0 * nonzero))
    omega2 = float(np.mean(omega_estimates)) if omega_estimates else 0.0
    if (
        not np.isfinite(sparse_iv)
        or sparse_iv <= 0
        or not np.isfinite(omega2)
        or omega2 <= 0
    ):
        return 1
    xi = np.sqrt(omega2 / sparse_iv)
    return int(np.clip(np.rint(3.5134 * xi ** (4 / 5) * n ** (3 / 5)), 1, n - 1))


def parzen_realized_kernel(log_prices, target_minutes, bandwidth=None):
    r = interval_returns(log_prices, target_minutes, 1, 0)
    if bandwidth is None:
        bandwidth = feasible_parzen_bandwidth(log_prices, target_minutes, NOISE_SPACING)
    if bandwidth < 1 or bandwidth >= len(r):
        raise ValueError("bandwidth must be between 1 and n-1")
    value = realized_autocovariance(r, 0)
    for h in range(1, bandwidth + 1):
        value += 2 * parzen_weight(h / (bandwidth + 1)) * realized_autocovariance(r, h)
    return float(value)


def price_grid_proxy(log_prices, target_minutes):
    prices = np.exp(np.asarray(log_prices)[BUFFER_MINUTES - 1 :])
    unique = np.unique(np.round(prices, 12))
    increments = np.diff(unique)
    increments = increments[increments > 0]
    return (
        float(np.quantile(increments, 0.05) / np.median(prices))
        if len(increments)
        else np.nan
    )


def compute_measure_record(log_prices, target_minutes):
    intervals = SIGNATURE_INTERVALS
    signature = {
        interval: offset_averaged_rv(log_prices, target_minutes, interval)["mean"]
        for interval in intervals
    }
    returns_1m = interval_returns(log_prices, target_minutes, 1, 0)
    rv1 = signature[1]
    rv5 = realized_variance(log_prices, target_minutes, 5, 0)
    bandwidth = feasible_parzen_bandwidth(log_prices, target_minutes, NOISE_SPACING)
    rk = parzen_realized_kernel(log_prices, target_minutes, bandwidth)
    if signature[30] > 0:
        normalized = np.array([signature[k] / signature[30] for k in intervals])
        log_x = np.log(np.asarray(intervals, dtype=float))
        signature_area = float(
            np.trapezoid(np.abs(normalized - 1), x=log_x) / (log_x[-1] - log_x[0])
        )
    else:
        normalized = np.full(len(intervals), np.nan)
        signature_area = np.nan
    signature_slope = float(
        np.polyfit(
            np.log(np.asarray(intervals, dtype=float)),
            np.log(np.maximum([signature[k] for k in intervals], 1e-300)),
            1,
        )[0]
    )
    record = {
        "RV_1m": rv1,
        "RV_5m": rv5,
        "HL_AC1": hansen_lunde_ac1(log_prices, target_minutes),
        "RV_5m_AvgOffsets": signature[5],
        "Parzen_RK": rk,
        "RK_Bandwidth": bandwidth,
        "Noise_Gap": np.log(rv1 / rk) if rv1 > 0 and rk > 0 else np.nan,
        "Norm_ACV1": realized_autocovariance(returns_1m, 1) / rv1
        if rv1 > 0
        else np.nan,
        "Signature_Area": signature_area,
        "Signature_Slope": signature_slope,
        "Zero_Return_Share": float(np.mean(returns_1m == 0)),
        "Relative_Grid_Q05": price_grid_proxy(log_prices, target_minutes),
    }
    record.update({f"Sig_{k}m": signature[k] for k in intervals})
    record.update(
        {f"ACV_{h}": realized_autocovariance(returns_1m, h) for h in ACV_LAGS}
    )
    return record


def simulate_day(
    kind="efficient", true_iv=4e-4, noise_sd=8e-4, seed=1, target_minutes=1440
):
    rng = np.random.default_rng(seed)
    n_prices = BUFFER_MINUTES + target_minutes
    efficient_ret = rng.normal(0, np.sqrt(true_iv / target_minutes), n_prices - 1)
    efficient = np.r_[0.0, np.cumsum(efficient_ret)]
    noise = np.zeros(n_prices)
    if kind == "iid_noise":
        noise = rng.normal(0, noise_sd, n_prices)
    elif kind == "dependent_noise":
        u = rng.normal(0, noise_sd, n_prices + 1)
        noise = u[1:] - 0.6 * u[:-1]
    elif kind == "stale_rounding":
        observed = np.round(np.exp(efficient), 3)
        return np.log(observed), float(np.sum(efficient_ret[BUFFER_MINUTES - 1 :] ** 2))
    elif kind != "efficient":
        raise ValueError(kind)
    return efficient + noise, float(np.sum(efficient_ret[BUFFER_MINUTES - 1 :] ** 2))
