# Data Analysis in the Digital Economy: Market Microstructure and Integration

**Mahdi Heidarpoor**  
Statistical computing, high-frequency time-series analysis, and empirical data science in the digital economy.

This project investigates market microstructure, temporal synchronization, and structural integration using one-minute Binance Spot closing prices for 40 cryptocurrencies in five economic sectors from July 2021 through June 2026. Tokenized gold (PAXG) provides a separate benchmark on the same exchange.

[Research paper](paper/market-microstructure.pdf) · [English presentation](presentations/presentation-en.pdf) · [Russian presentation](presentations/presentation-ru.pdf)

## Findings

| Question | Empirical result |
| --- | --- |
| Which sampling frequency best measures variance? | UTC-aligned five-minute realized variance, compared using asset-month summaries, was closest to the feasible Parzen kernel for 25 of 40 assets. The Hansen–Lunde one-lag correction was closest for the other 15. Median absolute log deviations were 0.062, 0.070 and 0.119 for five-minute RV, the one-lag correction and one-minute RV, respectively. |
| Do assets share a trading clock? | Eight of 12 contrasts between eight-hour UTC windows passed both Holm correction and simultaneous 95% inference. The bootstrap resampled the same blocks of dates across all 40 assets, preserving cross-asset dependence. |
| Do sectors converge? | In Currency, dispersion fell on all four measures. Only the Noise Gap trend survived correction across the four outcomes. The sector patterns give little support to uniform long-run convergence. |
| Does the underlying asset still matter? | PAXG differed from all five sector medians on all four measures in all three windows. All 60 simultaneous intervals excluded zero at each of four block lengths. |
| Do scheduled announcements leave a trace? | Across 40 FOMC statements, Bitcoin’s first-hour Signature Area increased relative to matched controls (Holm *p* = 0.0044). Ether’s estimate was positive with Holm *p* = 0.0615. |

![Offset-averaged realized variance relative to the 30-minute reference, for the full panel and five sectors](figures/volatility-signatures.png)

## Measurement and inference

The pipeline verifies archive checksums, normalizes millisecond and microsecond timestamps, and constructs exact UTC price grids. Missing or duplicated minute timestamps and nonpositive or nonfinite prices invalidate affected grids. Four outcomes describe different aspects of market quality: the log ratio of one-minute variance to the kernel (Noise Gap), normalized lag-one autocovariance, Signature Area across sampling frequencies, and the fraction of unchanged one-minute closes.

The fixed panel keeps asset composition constant over 60 months. Sector permutations operate on assets, convergence tests use monthly within-sector dispersion, and synchronized calendar blocks preserve dependence across assets and windows. The results describe Binance Spot USDT pairs over the study period.

![UTC-window estimates and joint 95% intervals for the four market-quality measures](figures/utc-window-contrasts.png)

## Code and reproduction

| Location | Contents |
| --- | --- |
| [Executed notebook](research.ipynb) | Asset selection, archive acquisition, grid construction, panel estimation and inference, with saved tables and figures from the checkpoint run. |
| [Python modules](analysis/) | Estimators, resampling, panel-level analysis and manuscript figures. |
| [Study inputs](inputs/) | Source-attributed selection metadata and the Federal Reserve announcement calendar. |
| [Results](results/) · [Figures](figures/) | Machine-readable study estimates, asset profiles and selected manuscript figures. |

To inspect the computation with no market-data download, install the requirements, run the estimator checks and regenerate the first figure. The notebook includes saved scientific outputs from a sequential checkpoint run. The reproduction guide covers the checkpoint, processed-panel and full historical workflows. [Data and reproduction](REPRODUCTION.md)

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m analysis.signature_figure
```

## Recognition

This research received finalist recognition in a 2026 research competition organized by the Moscow Chamber of Commerce and Industry (MCCI).

## Research supervision

Professor Anatoly Peresetsky, HSE University.

## Citation and copyright

Heidarpoor, M. (2026). *Microstructure Noise and Market Integration in the 24/7 Digital Economy: Evidence from Cryptocurrency Markets, 2021–2026*. Research manuscript. [Citation metadata](CITATION.cff)

Copyright © 2026 Mahdi Heidarpoor. All rights reserved. [Terms of use](LICENSE)
