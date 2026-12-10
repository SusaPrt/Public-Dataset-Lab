# Public Dataset Lab

Notes and code for exploring and preprocessing public datasets.

## Studies

- [Human Activity Recognition](studies/human_activity_recognition/README.md) - work in progress
- [Image Classification](studies/image_classification/README.md) · planned
- [Time Series Forecasting](studies/time_series_forecasting/README.md) · planned
- [Text Classification](studies/text_classification/README.md) · UCI SMS Spam Collection

The study READMEs list the datasets and link to the notebooks. Open a notebook
on GitHub to see the analysis, results, and plots.

## Setup

Use Python 3.11 and install the dependencies with `uv`:

```sh
uv sync --locked
```

For notebook support, run `uv sync --locked --group notebook`.

## Where things go

- `studies/` contains the notebooks and their settings in `configs/`.
- `src/datasets/` contains the download and loading code.
- `src/preprocessing/`, `src/analysis/`, and `src/visualization/` hold code shared across studies.
- `data/` is a local cache excluded from Git. Original files go in `data/<dataset_id>/raw/`, with generated files in `interim/` or `processed/`.

Each notebook explains how to get its data and rerun the analysis. Include the
source, version, license, download steps, and checksum when available. Use
environment variables for credentials.

For predictive studies, split related samples as a group before fitting
preprocessing steps. Record the seed when a step uses randomness.
