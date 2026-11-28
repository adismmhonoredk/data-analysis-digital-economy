"""Dependence-aware resampling shared by the UTC-window and gold analyses."""

import numpy as np


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Holm family-wise adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    scaled = (m - np.arange(m)) * p[order]
    adjusted_sorted = np.minimum(1.0, np.maximum.accumulate(scaled))
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted


def circular_block_null_means(
    values: np.ndarray,
    block_length: int,
    n_boot: int,
    seed: int,
    batch_size: int = 250,
) -> np.ndarray:
    """
    Circular moving-block bootstrap under the joint zero-mean null.

    Every replicate resamples the same date blocks for all 60 comparisons.  This
    preserves contemporaneous dependence across outcomes, windows, and sectors.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Bootstrap input must be a finite date-by-comparison matrix.")

    n_dates, n_series = x.shape
    block = int(min(max(1, block_length), n_dates))
    centered = x - x.mean(axis=0, keepdims=True)

    def all_circular_sums(length: int) -> np.ndarray:
        if length == 0:
            return np.zeros((n_dates, n_series), dtype=float)
        extended = np.vstack([centered, centered[: length - 1]])
        cumulative = np.vstack(
            [np.zeros((1, n_series), dtype=float), np.cumsum(extended, axis=0)]
        )
        starts = np.arange(n_dates)
        return cumulative[starts + length] - cumulative[starts]

    full_blocks = n_dates // block
    remainder = n_dates % block
    full_sums = all_circular_sums(block)
    remainder_sums = all_circular_sums(remainder) if remainder else None

    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, n_series), dtype=float)
    starts_per_draw = full_blocks + int(remainder > 0)

    for first in range(0, n_boot, batch_size):
        last = min(first + batch_size, n_boot)
        size = last - first
        starts = rng.integers(0, n_dates, size=(size, starts_per_draw))
        totals = full_sums[starts[:, :full_blocks]].sum(axis=1)
        if remainder:
            totals += remainder_sums[starts[:, -1]]
        draws[first:last] = totals / n_dates

    return draws
