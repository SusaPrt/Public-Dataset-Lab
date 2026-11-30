# Public Dataset Lab

Notes and code for exploring and preprocessing public datasets.

## Studies

- [Human Activity Recognition](studies/human_activity_recognition/README.md) · HAPT (UCI 341)
- [Image Classification](studies/image_classification/README.md) · planned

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

## References

- Reyes-Ortiz, J., Anguita, D., Oneto, L., & Parra, X. (2015). *Smartphone-Based Recognition of Human Activities and Postural Transitions* [Data set]. UCI Machine Learning Repository. [DOI 10.24432/C54G7M](https://doi.org/10.24432/C54G7M).
