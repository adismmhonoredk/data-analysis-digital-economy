# Data and reproduction

Use Python 3.12 and run commands from the repository root. A local virtual environment keeps the research dependencies together.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. Generated tables and figures go to `workspace/03_outputs/`. To select another **local working copy**, set the environment variable `MICROSTRUCTURE_WORKSPACE` to an absolute path before launching Python or Jupyter. Generated outputs can replace files with the same names in that workspace.

## Run without market data

```bash
python -m unittest discover -s tests -v
python -m analysis.signature_figure
```

The 11 estimator checks cover return counts, variance and autocovariance identities, a kernel quadratic form, price-scale invariance and timestamp units. The second command rebuilds the sampling-frequency figure from its published 36-row source table and writes `workspace/03_outputs/figures/volatility-signatures.png`.

## Run from processed panels

Place the following Parquet files under `workspace/02_data/processed/`. They are produced by the notebook and excluded from the repository. Months are formatted as `YYYY-MM`; dates refer to UTC.

| File | Grain and study dimensions | Fields used by these commands |
| --- | --- | --- |
| `asset_month_panel_fixed.parquet` | One asset per month. 2,460 rows including 60 PAXG benchmark rows. | `asset`, `analysis_role`, `dacs_sector`, `year_month`, four outcomes, `RV_1m`, `RV_5m`, `HL_AC1`, `Parzen_RK`. |
| `window_panel_confirmatory_fixed.parquet` | One asset per date and UTC window. 224,223 rows before restricting to common dates. | `asset`, `analysis_role`, `dacs_sector`, `date`, `window`, four outcomes. |
| `fomc_hourly_panel.parquet` | One observation per asset and sampled timestamp. 400 rows across 40 announcements, two assets, one event hour and four controls. | `event_id`, `asset`, `kind` (event or control), `timestamp`, four outcomes. |

The four outcome columns are `Noise_Gap`, `Norm_ACV1`, `Signature_Area` and `Zero_Return_Share`. The primary role is `primary_sector_asset`. PAXG is identified separately by its asset symbol. The window labels are `W1_00_08`, `W2_08_16` and `W3_16_24`.

```bash
python -m analysis.panel_results
python -m analysis.sector_trends
python -m analysis.gold_benchmark
python -m analysis.joint_inference
```

- `panel_results` uses the month and FOMC panels for the estimator ranking, asset-level sector permutations and first-hour announcement comparisons.
- `sector_trends` uses the month panel. It reconstructs each sector’s monthly median, asset distances and MAD, then runs the manuscript’s HAC regressions, leave-one-out checks and sector figures.
- `gold_benchmark` uses the window panel for the main 60 PAXG comparisons at the 14-day block length.
- `joint_inference` uses the window panel for the synchronized 9,999-draw bootstrap and PAXG block-length sensitivity. Its supplementary market-wide HAC check reads the locally generated monthly dispersion table, falling back to the copy in `results/` for a standalone run. The joint window estimates use 1,821 composition-complete dates.

Output CSVs retain their analysis filenames so they can be compared directly with the tables in `results/`. The primary sector convergence results are in `final_h2_sector_trends.csv`. The primary UTC-window results are in `final_audit_table_h3_synchronized_day_blocks.csv`. The notebook also reports a supplementary asset sign-flip test with a different dependence assumption.

## Run the executed notebook from its checkpoints

The saved notebook displays the outputs of a sequential checkpoint run. To repeat it, place the original study files at the paths listed in [the checkpoint checksum file](inputs/checkpoint-sha256.json), relative to the workspace, then run `jupyter lab research.ipynb` from the repository root and choose **Restart Kernel and Run All Cells**. The notebook checks the SHA-256 of each input before analysis.

The inputs are the June selection-liquidity cache, the archive and schema manifests, the all-period daily and window panels with their compact-cache record, the matched FOMC hourly panel, and the December 2024 and January 2025 BTC monthly archives and corresponding 15th-of-month daily files. The saved manifest supplies historical archive coverage. The two BTC months supply the local timestamp and grid checks. The notebook recomputes coverage decisions, asset-month measures, statistical tests, figures and comparisons against the repository tables.

## Rebuild from public sources

```bash
MICROSTRUCTURE_MODE=raw jupyter lab research.ipynb
```

Run the notebook in order with the repository as the working directory. Raw mode enables network downloads, extraction, Monte Carlo validation and the FOMC extension. The full historical run needs substantially more storage and compute time than the panel workflow.

1. **Selection.** The frozen input records pair histories, June 2021 capitalization, sector mappings, exclusions and source URLs. Its fixed June 2021 screen also uses Binance quote volume. The confirmatory period begins on 1 July 2021 and ends on 30 June 2026. Earlier history supports the selection step, return buffers and descriptive plots.
2. **Acquisition.** The code reads monthly Binance Spot USDT one-minute kline ZIPs, verifies the bulk archives against official SHA-256 checksums and records availability. Each kline contains open and close times, OHLC, base and quote volume, trade count, taker-buy volumes and an unused field. Use the one-minute close as the observed price. [Binance public data](https://data.binance.vision/) · [Archive specification](https://github.com/binance/binance-public-data)
3. **Measurement.** Exact calendar grids use a 30-minute price buffer. Daily and eight-hour windows yield offset-averaged variance signatures, first-order dependence, the feasible Parzen realized kernel and price-discreteness measures. The saved estimator-ranking table uses UTC-aligned `RV_5m`. Each asset contributes the median over months of the absolute log ratio between two asset-month medians. This distinguishes the table’s implementation from the daily offset-averaged comparison described in manuscript §3.2. Offset averages are used in the volatility signatures.
4. **Panels.** Daily medians within each asset-month form the monthly measures. Technical coverage determines the fixed panel. The pipeline also saves available-case panels. Monthly extraction partitions and manifests support resuming a run in the same workspace.
5. **Event matching.** The bundled calendar records statement timestamps and source links. The notebook matches each event hour to eligible control hours before assessing the BTC and ETH responses. [Federal Reserve calendars and statements](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm)

## Source attribution

Binance supplies the market observations. The Federal Reserve supplies FOMC announcement records. The asset metadata include row-level links for capitalization and classification sources; the study’s five economic sectors are frozen, DACS-aligned research mappings. The manuscript lists the official sources and estimator references. Third-party data, libraries and logos retain their respective terms.
