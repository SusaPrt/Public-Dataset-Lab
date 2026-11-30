# Human Activity Recognition

## HAPT (UCI 341)

How many windows can we label directly from continuous inertial recordings,
and which activities are least represented after filtering?

HAPT 2.1 contains three accelerometer axes in g and three gyroscope axes in
rad/s, sampled at 50 Hz. UCI lists the dataset under CC BY 4.0. See the
[dataset citation](../../README.md#references).

From the repository root, run:

```sh
uv sync --locked
MPLBACKEND=Agg uv run --locked python studies/human_activity_recognition/analyze_hapt.py
```

The loader downloads the official ZIP over HTTPS on first run, then reuses
`data/uci_hapt/raw/hapt.zip`. It checks the archive against the SHA-256
recorded in [the loader](../../src/datasets/hapt.py) and reads the raw members
directly. Each experiment pairs accelerometer and gyroscope rows by sample
position. The loader interprets annotation endpoints as one-based and
inclusive and uses `None` for samples outside annotated intervals.
Elapsed time can be derived from the sample index and sampling rate.

### Notebook

Open the [executed HAPT notebook](notebooks/01_hapt_inertial_windows.ipynb) on GitHub to see the signal
plots, window coverage, and activity counts. To rerun it locally, run
`uv sync --locked --group notebook` from the repository root, then open
the notebook in a Jupyter-compatible editor and select `.venv/bin/python`
as the kernel. Run the cells in order.

### First results

The analysis covers **61 experiments from 30 subjects** and 1,122,772
samples. Each experiment is segmented independently into 2.56-second
windows with 50% overlap. Incomplete windows are included in the candidate
count so their removals are visible. The filter requires a complete window,
finite readings, and a dominant label covering at least 80% of its samples.

| Metric | Windows |
| --- | ---: |
| Candidates | 17,513 |
| Retained with 80% label coverage | 11,300 |
| Retained with 100% label coverage | 10,354 |

The quality and labeling checks flagged 3,640 unannotated windows,
2,565 with insufficient label coverage, 60 incomplete windows, and 8 ties.
A window can receive multiple flags. No window received a nonfinite flag.
Saturation was not assessed because this run does not specify sensor limits.

Standing contributed 2,016 retained windows, while sit-to-stand contributed
51. This comparison describes the observed distribution before balancing.
Overlapping windows share samples and should not be treated as independent
observations.

![Number of retained windows per HAPT activity and subject](reports/figures/hapt-windows-by-subject.png)

## Segment and plot a recording

Pass one recording per subject and session. Rows are samples and columns are
sensor channels. If timestamps are available, pass them in seconds to split
at gaps longer than 1.5 sampling periods by default. Set `max_gap_s` to choose
a different threshold. Each window records its start index, exclusive stop
index, and whether it is complete. Call the functions with a recording or a
short excerpt when inspecting overlap visually.

```python
import numpy as np

from preprocessing import segment_windows
from visualization import plot_signals, plot_window_coverage

rate = 50
time = np.arange(350) / rate
signals = np.column_stack((np.sin(2 * np.pi * time), np.cos(2 * np.pi * time)))

windows = list(segment_windows(
    signals,
    sampling_rate_hz=rate,
    window_duration_s=2.56,
    overlap_ratio=0.5,
    incomplete="keep",
    timestamps_s=time,
))

plot_signals(signals, timestamps_s=time, channel_names=("x", "y"))
ax = plot_window_coverage(signals, windows, timestamps_s=time)
ax.figure.savefig("window-coverage.png", dpi=150, bbox_inches="tight")
```

By default, the segmenter uses 50 Hz, 2.56 seconds per window (128 samples),
50% overlap, and drops incomplete tails. With `incomplete="keep"`, each
continuous segment can yield a partial window if its tail contains samples
beyond the last complete window. The coverage plot marks partial windows in
orange. Windows retain the original signal values for subsequent quality checks.

## Label and check windows

Align annotations to sample indices within each recording and use `None`
for unannotated samples. By default, a window receives a label when one
activity accounts for at least 80% of all its samples. Ties and low coverage
are reported separately. Set `min_label_fraction=1.0` to keep only windows
with a single activity covering every sample.

The quality check rejects incomplete windows and windows with any nonfinite
sample by default. If the sensor range is known, pass `sensor_limits` in the
units of the input channels to flag rows at or beyond either limit. Use the
returned rejection reasons to document any filtering. Timestamp gaps are
handled earlier during segmentation.

```python
from analysis import assess_window_quality, window_distribution
from preprocessing import label_windows

# Reuse signals and windows from the segmentation example.
sample_labels = ["walk"] * 180 + ["sit"] * 170
decisions = label_windows(windows, sample_labels, min_label_fraction=0.8)
quality = assess_window_quality(windows)
subjects = ["subject-01"] * len(windows)

labels = [decision.label for decision in decisions]
before = window_distribution(labels, subjects)
keep = [
    i for i, (decision, check) in enumerate(zip(decisions, quality, strict=True))
    if decision.label is not None and check.accepted
]
after = window_distribution((labels[i] for i in keep), (subjects[i] for i in keep))
print(before, after)
```

Counts are indexed by activity and then subject. Unlabeled windows appear
under `None` if included. Reuse the same function with the indices selected
by training balance to compare distributions before and after undersampling.

## Balance training windows

For predictive studies, split by subject before balancing and leave the
validation and test distributions intact. Each training window needs one
activity label. Apply the returned indices to windows, labels, and any
associated metadata so they stay aligned.

```python
import numpy as np

from preprocessing import balance_windows

train_labels = np.array(["walk", "walk", "walk", "sit", "sit"])
keep = balance_windows(train_labels, seed=42)
balanced_labels = train_labels[keep]
```

The default strategy randomly undersamples each larger class to match the
smallest one. Set `max_per_class` to lower this count when needed. A rare class
can make the balanced set much smaller, so report class counts before and
after selection.
