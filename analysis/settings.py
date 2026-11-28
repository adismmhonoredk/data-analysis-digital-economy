"""Frozen study settings and local workspace paths."""

import os
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
WORKSPACE = (
    Path(os.environ.get("MICROSTRUCTURE_WORKSPACE", REPOSITORY / "workspace"))
    .expanduser()
    .resolve()
)
PROCESSED = WORKSPACE / "02_data" / "processed"
TABLES = WORKSPACE / "03_outputs" / "tables"
SEED = 20210801
SIGNATURE_INTERVALS = (1, 2, 5, 10, 15, 30)
ACV_LAGS = (1, 2, 3, 4, 5)
NOISE_SPACING = 2
OUTCOMES = ["Noise_Gap", "Norm_ACV1", "Signature_Area", "Zero_Return_Share"]
