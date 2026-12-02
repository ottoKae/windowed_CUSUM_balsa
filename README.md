# Windowed CuSum: Mapping rotational harvesting in balsa plantations with Sentinel-1 time series

<p align="center">
  <a href="configs/requirements-reproduce.txt"><img src="https://img.shields.io/badge/Python-3.12_tested-3776AB?logo=python&amp;logoColor=white" alt="Python 3.12 tested"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Software-1.0.0-blue" alt="Software version 1.0.0"></a>
  <a href="https://github.com/ottoKae/windowed_CUSUM_balsa/actions/workflows/ci.yml"><img src="https://github.com/ottoKae/windowed_CUSUM_balsa/actions/workflows/ci.yml/badge.svg?branch=main" alt="Public source checks"></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code_license-MIT-green" alt="Code license: MIT"></a>
  <a href="DATA_LICENSE"><img src="https://img.shields.io/badge/Data_license-CC_BY--NC--SA_4.0-green" alt="Data license: CC BY-NC-SA 4.0"></a>
  <a href="https://doi.org/10.5281/zenodo.24223182"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24223182.svg" alt="Data DOI: 10.5281/zenodo.24223182"></a>
</p>

<p align="center">
  <a href="README_ZH.md">中文</a> · <a href="manuscript_JAG/main.pdf">Paper</a> · <a href="manuscript_JAG/supplementary.pdf">Supplement</a> · <a href="https://doi.org/10.5281/zenodo.24223182">Dataset V1.0.0</a>
</p>

## About

How can we identify repeated harvests in the same plantation from years of radar observations and reconstruct its harvest history? Using Ecuadorian balsa plantations as a case study, this project follows fixed 30 m pixels through monthly Sentinel-1 time series, linking pixelwise change detection, stand-level event aggregation and spatial differences in timing within events.

This repository provides the methods, runnable workflows, aggregate results and manuscript materials for *Mapping rotational harvesting from decadal Sentinel-1 time series with windowed CuSum: A case study of Ecuadorian balsa plantations*. The study dataset is published separately on Zenodo.

## Method overview

**Monthly Sentinel-1 series → Windowed CuSum pixel detections → TDA stand reports → Conditional STP timing groups**

[![Figure 2: Windowed CuSum, TDA and STP workflow](docs/assets/figure02_workflow.png)](manuscript_JAG/figures/fig02_workflow.pdf)

*Figure 2 | Method workflow. Detection within local time windows provides pixel response dates; TDA aggregates staggered responses within a stand into harvest reports; STP describes spatial differences in detection timing within each report. Click the image to open the original PDF.*

- **Windowed CuSum** detects negative backscatter changes against a moving local context, allowing multiple responses to be recorded for the same pixel.
- **Temporal Detection Aggregation (TDA)** uses fixed pixel-to-stand membership to aggregate pixel detections into stand-level events and their response ranges.
- **Spatial Timing Partitioning (STP)** partitions qualifying events into spatial groups with different response timing. These groups do not add harvest events to the stand history.

See the [algorithm guide](docs/ALGORITHM.md) for definitions, default settings and code entry points.

## Main results

### National harvest patterns

[![Figure 6: National balsa harvest patterns in Ecuador](docs/assets/figure06_national_harvest_patterns.png)](manuscript_JAG/figures/fig07_national_harvest_patterns.pdf)

*Figure 6 | Balsa harvest patterns in mainland Ecuador, 2017–2025. Panels show harvest-event counts by canton, median inter-harvest intervals within 10-km hexagons, interval distributions across climate zones and quarterly national trends. Click the image to open the original PDF.*

The national application covers 3,364 evaluable stands and produces 6,303 TDA event reports, supporting analysis of the spatial distribution and temporal patterns of repeated harvesting.

### Stand harvest histories and within-event timing

[![Figure 7: Stand harvest histories and spatial differences in timing within events](docs/assets/figure07_stand_harvest_histories.png)](manuscript_JAG/figures/fig06_stand_harvest_histories.pdf)

*Figure 7 | Stand harvest histories. Each panel group shows the latest pixelwise detection months, monthly detected-pixel counts with TDA event spans, and STP timing groups within events. Click the image to open the original PDF.*

Stand reports retain the links between pixel detections and events, showing both repeated harvesting in the same stand and spatial differences in response timing within each event.

### Progressive detector component ablation

Components of the pixel detector are added sequentially under the same TDA aggregation and evaluation rules. The table below corresponds to Table 3 in the paper; metrics are calculated at the **stand-event level**.

| Cumulative configuration | Precision | Recall | F1 | Adjacent-harvest pair recovery |
|---|---:|---:|---:|---:|
| Full-record CuSum | 0.810 | 0.531 | 0.641 | 18.0% |
| + Local windows | 0.429 | 0.952 | 0.592 | 93.4% |
| + Decision-interval admission | 0.538 | 0.946 | 0.686 | 91.7% |
| + Negative-direction screening | 0.538 | 0.946 | 0.686 | 91.7% |
| + Permutation screening | 0.782 | 0.901 | **0.837** | 83.9% |

Evaluation covers 459 reference stands, 1,049 harvest records and 590 adjacent reference harvest pairs. Each row after the baseline adds one component to the preceding configuration. Pair recovery is the proportion of adjacent reference pairs for which both harvests are matched. Within each stand, one-to-one matching tests whether a TDA report's first–last response range overlaps the reference month ±1 month.

Local windows improve the recovery of repeated harvests, while subsequent screening improves the balance between precision and recall. See the [ablation results CSV](results/summary/table03_components.csv) and [adjacent-configuration comparisons](results/summary/table03_adjacent_effects.csv) for full values and confidence intervals for incremental effects.

## Quick start

Use a fresh Python 3.12 environment. Clone the repository, install dependencies from its root directory and run the synthetic example:

```sh
git clone https://github.com/ottoKae/windowed_CUSUM_balsa.git
cd windowed_CUSUM_balsa
python -m pip install ".[io,validation]" -c configs/requirements-reproduce.txt
python scripts/run_current_pipeline.py --output .test-tmp/first-demo
```

The example runs the actual detector, TDA and STP without downloading study data. It should produce **72 pixel detections, 2 TDA reports and 4 STP groups**. Inspect `summary.json`, `pixel_detections.csv`, `tda_events.csv` and `stp_groups.csv` in the output directory. Use a new output directory for each run.

## Data and reproduction

GitHub provides the code, manuscript figures and aggregate results. [Zenodo V1.0.0](https://doi.org/10.5281/zenodo.24223182) provides stand boundaries, harvest references, monthly VV/VH arrays and frozen results.

For reference-cohort reproduction, download `balsa_stands_references_V1.0.0.zip`, `balsa_reference_STS_V1.0.0.zip` and `balsa_results_replay_V1.0.0.zip`, then extract them together into `data/local/zenodo/`. Their contents combine into a shared `dataset/` directory. National replay additionally requires `balsa_national_STS_V1.0.0.zip`.

Run detection and evaluation for the reference cohort from the repository root:

```sh
python scripts/run_current_pipeline.py --input-dir data/local/zenodo/dataset/timeseries/reference_stands --output runs/reference-replay --workers 4 --stp-replay data/local/zenodo/dataset/reproduction/stp_replay
python scripts/experiments/evaluate_reports.py --references data/local/zenodo/dataset/references/harvest_events.csv --reports current runs/reference-replay/tda_events.csv --draws data/local/zenodo/dataset/reproduction/bootstrap_draws.npy --output runs/reference-score
```

The default detector uses VV, a 36-month context window, a central 12-month decision interval, a 12-month stride and a permutation-test threshold of 0.025. These commands use the released STP replay inputs and bootstrap draws; evaluation should reproduce the final row of the ablation table.

To check the published aggregate tables without rerunning detection:

```sh
python scripts/experiments/check_published_results.py
```

See the [dataset guide](dataset/README.md) for national replay. The [reproduction guide](docs/REPRODUCIBILITY.md) covers input contracts, tests and replay settings. Some historical experiments and exact figure redraws also require the source data or layout assets documented for those workflows.

## Using your own data

The current entry point accepts preprocessed monthly pixel series. The input directory must contain three files:

| File | Contents |
|---|---|
| `units.csv` | Fixed pixel IDs, track/grid IDs and native row/column indices, in the same row order as the numerical array |
| `membership.csv` | Each pixel's stand membership and original record index |
| `monthly_vv.npy` | VV values in dB, with shape `(pixels, 126 months)`; missing values are `NaN` |

The current interface uses a fixed calendar from **January 2016 to June 2026**, with a reporting period of **2017–2025**. Inputs must follow the existing track-selection and observation-validity rules. See the [input specification](docs/REPRODUCIBILITY.md#supplied-pixel-inputs) for required fields and row ordering.

```sh
python scripts/run_current_pipeline.py --input-dir data/local/my_inputs --output runs/my_application
```

The main outputs are:

| File | Meaning |
|---|---|
| `pixel_detections.csv` | Pixel response dates accepted by detection and screening |
| `tda_events.csv` | Stand events, first–last response dates and support information |
| `stp_groups.csv` | Spatial timing groups within stand events |
| `stand_summary.csv` | Stand event counts and observation-completeness status |
| `stand_monthly_observation.csv` | Monthly stand states, including detected activity, observed non-detection and unknown coverage |
| `summary.json` | Run counts and settings summary |

Stands with insufficient observations retain their observation status. Interpret event counts together with observation coverage.

## Code and documentation

| Entry | Contents |
|---|---|
| [Algorithm guide](docs/ALGORITHM.md) · [Source guide](src/README.md) | Definitions and implementation entry points for the detector, TDA and STP |
| [Repository layout](docs/REPOSITORY_GUIDE.md) | Folder responsibilities, script dependencies and public/research test boundaries |
| [Running and reproducing](docs/REPRODUCIBILITY.md) | Input formats, evaluation rules, replay and tests |
| [Experiment index](scripts/experiments/README.md) | Component ablation, configuration sensitivity and benchmark methods |
| [Result tables](results/README.md) | Aggregate paper results and their sources |
| [Figure index](docs/FIGURES.md) | Code, inputs and original PDFs for the seven manuscript figures |
| [Dataset guide](dataset/README.md) | Data packages, reading instructions and national replay |
| [Repository guide](docs/REPOSITORY_GUIDE.md) · [Test guide](tests/README.md) | Directory roles and verification entry points |

## Citation and licences

Please cite the accompanying [paper](manuscript_JAG/main.pdf) and record the software and dataset versions used.

- **Software:** citation metadata are provided in [CITATION.cff](CITATION.cff). The code is released under the [MIT licence](LICENSE).
- **Dataset V1.0.0:** citation metadata are provided in [dataset/CITATION.cff](dataset/CITATION.cff). The version DOI is [10.5281/zenodo.24223182](https://doi.org/10.5281/zenodo.24223182), and the dataset uses **CC BY-NC-SA 4.0**. See [DATA_LICENSE](DATA_LICENSE) for details.
