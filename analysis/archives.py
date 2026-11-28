"""Read Binance Spot monthly kline archives and normalize timestamp units."""

import csv
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trade_count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]


def read_kline_zip_pandas(path):
    with zipfile.ZipFile(path) as zf:
        members = [name for name in zf.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"expected one CSV, found {len(members)}")
        with zf.open(members[0]) as handle:
            first = handle.readline().decode("utf-8").strip()
        first_token = next(csv.reader([first]))[0]
        has_header = not first_token.strip().replace(".", "", 1).isdigit()
        with zf.open(members[0]) as handle:
            return pd.read_csv(
                handle,
                header=0 if has_header else None,
                names=None if has_header else KLINE_COLUMNS,
            )


def timestamp_unit(values):
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return None
    digits = numeric.astype("int64").abs().astype(str).str.len()
    units = np.where(digits <= 13, "ms", np.where(digits <= 16, "us", "unknown"))
    unique = pd.unique(units)
    return (
        unique[0] if len(unique) == 1 and unique[0] != "unknown" else "mixed_or_unknown"
    )


def file_signature(path):
    path = Path(path)
    if not path.exists():
        return None
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


NUMERIC_FLOAT = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "taker_buy_volume",
    "taker_buy_quote_volume",
]


def parse_binance_kline(path, pair=None):
    pdf = read_kline_zip_pandas(path)
    if list(pdf.columns) != KLINE_COLUMNS:
        pdf.columns = KLINE_COLUMNS
    for col in ["open_time", "close_time", "trade_count"]:
        pdf[col] = pd.to_numeric(pdf[col], errors="raise").astype("int64")
    for col in NUMERIC_FLOAT:
        pdf[col] = pd.to_numeric(pdf[col], errors="raise").astype("float64")
    unit = timestamp_unit(pdf["open_time"])
    if unit not in {"ms", "us"}:
        raise ValueError(
            f"mixed or unsupported timestamp unit in {Path(path).name}: {unit}"
        )
    pdf["open_utc"] = pd.to_datetime(pdf["open_time"], unit=unit, utc=True)
    pdf["close_utc"] = pd.to_datetime(pdf["close_time"], unit=unit, utc=True)
    pdf["pair"] = pair or Path(path).name.split("-1m-")[0]
    pdf["timestamp_unit"] = unit
    return pdf.sort_values("open_utc").reset_index(drop=True)
