# Public Dataset Lab

Reproducible preprocessing and exploratory analysis of public datasets across data modalities and application domains.

## Organization

- `studies/`: research questions, dataset configurations, notebooks, and readable reports. A study may use multiple datasets.
- `src/datasets/`: dataset acquisition and loading adapters.
- `src/preprocessing/`: reusable transformations.
- `src/analysis/`: reusable statistics and data-quality checks.
- `src/visualization/`: reusable plotting functions.
- `tests/`: focused tests for data loading and transformations.
- `data/`: ignored local cache of original and derived data.

## Studies

- [Human Activity Recognition](studies/human_activity_recognition/README.md) uses HAPT (UCI 341) for its first study.
- [Image Classification](studies/image_classification/README.md) is awaiting a dataset.

Each study README will summarize the findings and link to notebooks with rendered outputs and selected figures.

## Dataset acquisition

This project is not tied to a single provider. Depending on the dataset, acquisition may use a repository client, direct HTTP download, an API, a dataset library, or a documented manual download.

In each study README, link to the project reference and record the dataset ID and version,
retrieval date, license, exact acquisition steps, and any client version or
access requirements. Document the expected files, checksums, loading steps,
and how the local cache is reused. Keep credentials in environment variables.

Store original files unchanged under `data/<dataset_id>/raw/`. Use
`interim/` for intermediate outputs and `processed/` for final outputs
that can be regenerated. The entire local data cache is ignored by Git.

## Environment

The project targets Python 3.11. Use `uv` to install the dependencies from
the committed lockfile.

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests
```

## Adding a study

In the study README:

1. Describe the context and analysis questions.
2. Document datasets and acquisition, including schema, units, and labels.
3. List reproduction commands, configuration files, and notebook order.
4. Summarize exploratory checks, preprocessing choices, and their effects.
5. Present findings, limitations, figures, and source references.

Use `configs/` for study parameters, `notebooks/` for ordered analyses, and
`reports/figures/` for selected figures. Keep format-specific code in loading
adapters and reusable transformations in the Python package. For predictive
studies, define splits before fitting transformations and keep related samples
together to avoid leakage. Record random seeds where relevant.

## References

- Reyes-Ortiz, J., Anguita, D., Oneto, L., & Parra, X. (2015). *Smartphone-Based Recognition of Human Activities and Postural Transitions* [Data set]. UCI Machine Learning Repository. [DOI 10.24432/C54G7M](https://doi.org/10.24432/C54G7M).
