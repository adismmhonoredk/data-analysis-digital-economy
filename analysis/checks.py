"""Deterministic identities used in the original estimator validation."""

import numpy as np
import pandas as pd
from .archives import timestamp_unit
from .estimators import (
    BUFFER_MINUTES,
    simulate_day,
    interval_returns,
    realized_variance,
    hansen_lunde_ac1,
    parzen_weight,
    parzen_realized_kernel,
)


def deterministic_tests():
    log_prices, _ = simulate_day("efficient", seed=77)
    returns = interval_returns(log_prices, 1440, 1, 0)
    manual_rv = float(returns @ returns)
    manual_acv1 = float(returns[1:] @ returns[:-1])
    short_prices = log_prices[: BUFFER_MINUTES + 60]
    short_returns = interval_returns(short_prices, 60, 1, 0)
    bandwidth = 5
    index = np.arange(len(short_returns))
    distance = np.abs(index[:, None] - index[None, :])
    weight_matrix = np.where(
        distance <= bandwidth,
        np.vectorize(parzen_weight)(distance / (bandwidth + 1)),
        0.0,
    )
    quadratic_kernel = float(short_returns @ weight_matrix @ short_returns)
    direct_kernel = parzen_realized_kernel(short_prices, 60, bandwidth)
    tests = [
        (
            "RV identity",
            np.isclose(realized_variance(log_prices, 1440, 1), manual_rv, atol=1e-15),
        ),
        (
            "AC1 identity",
            np.isclose(
                hansen_lunde_ac1(log_prices, 1440),
                manual_rv + 2 * manual_acv1,
                atol=1e-15,
            ),
        ),
        (
            "Parzen quadratic-form identity",
            np.isclose(direct_kernel, quadratic_kernel, atol=1e-15),
        ),
        ("Parzen nonnegative in deterministic path", direct_kernel >= -1e-15),
        (
            "price-scale invariance",
            np.isclose(
                realized_variance(log_prices + np.log(10), 1440, 1),
                manual_rv,
                atol=1e-15,
            ),
        ),
        ("day return count", len(returns) == 1440),
        ("hour return count", len(interval_returns(short_prices, 60, 5, 0)) == 12),
        (
            "window return count",
            len(interval_returns(log_prices[: BUFFER_MINUTES + 480], 480, 5, 0)) == 96,
        ),
        (
            "ms detection",
            timestamp_unit(pd.Series([1609459200000, 1609459260000])) == "ms",
        ),
        (
            "us detection",
            timestamp_unit(pd.Series([1735689600000000, 1735689660000000])) == "us",
        ),
        (
            "mixed detection",
            timestamp_unit(pd.Series([1609459200000, 1735689660000000]))
            == "mixed_or_unknown",
        ),
    ]
    return pd.DataFrame(tests, columns=["test", "pass"])
