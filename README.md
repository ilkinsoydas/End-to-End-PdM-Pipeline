# End-to-End Predictive Maintenance Pipeline

A collaborative research project for estimating the **Remaining Useful Life
(RUL)** of turbofan engines using machine learning and deep learning.

Our four-person team explores data preparation, model development, and
prediction error analysis using **NASA N-CMAPSS DS02-006**. Earlier
C-MAPSS FD001 experiments are also preserved in the repository.

> **Status: Active development.** Model experiments, diagnostic analyses,
> and integration across branches are ongoing. Results are preliminary;
> this repository does not yet represent a completed production system.

## Models

Our experiments include:

| Model | Approach |
|---|---|
| Random Forest | Tree ensemble using statistical window features |
| XGBoost | Gradient-boosted tree regression |
| CNN | One-dimensional convolutions over sensor sequences |
| LSTM | Recurrent models, including stacked, bidirectional, and attention variants |
| TCN | Temporal convolutions with causal dilation and residual connections |

The `main` branch contains the shared project foundation: dataset exploration,
documentation, preprocessing, and validation utilities.

Model implementations, training scripts, and experiment results are maintained
in separate development branches. Switch to the relevant model branch before
following its training instructions.

## Dataset and Evaluation

| Property | Description |
|---|---|
| Dataset | N-CMAPSS DS02-006 |
| Target | RUL in remaining flight cycles |
| Development engines | 2, 5, 10, 16, 18, 20 |
| Official test engines | 11, 14, 15 |
| Development flights | 446 |
| Input variables | 14 physical sensors and 4 operating conditions |
| Validation | Six-fold Leave-One-Engine-Out (LOEO) |

The operating conditions are `alt`, `Mach`, `TRA`, and `T2`.
Model inputs are drawn from `W_dev` and `X_s_dev` during development, and from
`W_test` and `X_s_test` for the final evaluation.

Each LOEO fold uses five engines for training and the remaining engine
for validation. Official test engines are kept separate from development.
Performance is examined using MAE, RMSE, and additional diagnostic metrics
such as prediction bias.

## Shared Data Preparation

The shared preprocessing pipeline:

1. Validates the HDF5 structure.
2. Identifies engine and flight boundaries.
3. Creates complete windows within individual flights.
4. Preserves RUL labels and window identifiers.
5. Generates engine-level fold definitions.
6. Creates the official test windows separately from the folds.

The window length is **256 samples**. Experiments include **stride=1024**
and **stride=256** configurations. The latter produces **20,339 development
windows**. Check each branch and experiment configuration before comparing
results.

The active settings and output directory are defined in
`n_cmapss/preprocessing/config.py`. Verify this configuration before
generating data, as defaults may differ between branches.

Deep learning models consume ordered sequences. Tabular models use
model-specific features, including window mean, standard deviation,
minimum, and maximum.

Fair comparisons require the same window version, labels, and fold
definitions. Learned preprocessing must be fitted on training data only.

## Shared Test Set

All models are evaluated on the same official test windows.

| Engine | Flight class (`Fc`) | Flights | Windows |
|---|---|---|---|
| 11 | 3 | 59 | 2,562 |
| 14 | 1 | 76 | 570 |
| 15 | 2 | 67 | 1,661 |
| **Total** | | **202** | **4,793** |

The test set always uses `WINDOW_SIZE = 256` and `TEST_STRIDE = 256`.
`TEST_STRIDE` is independent of the development `STRIDE`. Do not change it for
an individual model, because the results would no longer be comparable.

### Loading the Test Windows

Run the shared pipeline once (see [Getting Started](#getting-started)). It
writes `test_window_metadata.csv` to
`n_cmapss/processed/window_256_stride_256/`. This file is not tracked by Git.
Then load the windows with the same data loader used for development:

```python
from n_cmapss.preprocessing.data_loader import (
    NCmapssDataLoader,
    load_test_windows,
)

test_windows = load_test_windows()

with NCmapssDataLoader() as loader:
    for features, targets, records in loader.iter_batches(test_windows):
        ...  # raw features: (batch, 256, 18), targets: RUL
```

The loader returns **raw, unscaled** values. Each window records its partition,
so development and test windows are always read from the correct tables.

### Preparing Inputs for Each Model

| Model | Test input |
|---|---|
| Random Forest, XGBoost | The same window features used in training, e.g. `build_feature_matrix(test_windows, feature_names)` |
| CNN, LSTM | Raw sequences, transformed with the scaler fitted during training |
| TCN | Saved scaler and reference model, plus healthy baselines from each test engine |

Always reuse the preprocessing objects saved with the trained model. Call
`transform` on test data, never `fit` or `fit_transform`.

For a TCN run that uses operating condition and healthy baseline normalization:

```python
import joblib

from n_cmapss.features.dl_sequences import (
    FeatureStandardizer,
    load_normalized_sequences,
)
from n_cmapss.features.healthy_baseline_normalization import (
    fit_healthy_baselines,
)

saved = joblib.load(run_directory / "preprocessing.joblib")

# Uses only sensor values from the first flights, never RUL labels.
references, end_cycles = fit_healthy_baselines(
    test_windows,
    initial_flights=saved["initial_flights"],
    reference_model=saved["reference_model"],
)
standardizer = FeatureStandardizer(
    scaler=saved["standard_scaler"],
    reference_model=saved["reference_model"],
    healthy_references=references,
    calibration_end_cycles=end_cycles,
    include_raw_sensors=saved.get("include_raw_sensors", False),
    include_t50_minus_t48=saved.get("include_t50_minus_t48", False),
    include_t30_minus_t24=saved.get("include_t30_minus_t24", False),
)
tcn_windows = [
    window for window in test_windows
    if window.cycle > end_cycles[window.unit]
]
sequences, targets = load_normalized_sequences(tcn_windows, standardizer)
```

### Preventing Data Leakage

- Select features, hyperparameters, epochs, and seeds using development folds.
- Fix the final configuration before looking at any test result.
- Do not adjust a model after seeing its test score.

Shared functions that learn from data (fold splitting, `FeatureStandardizer.fit`,
the operating condition reference model, and RUL-based feature analysis) raise an
error when they receive test windows. Scalers created inside individual notebooks
are **not** covered by these checks.

### Comparing Models

The TCN uses the first two flights of each engine for calibration and cannot
predict them. Compare all models on the windows that every model can predict:

```python
common_windows = [window for window in test_windows if window.cycle >= 3]
```

This leaves **4,629 windows**. Report MAE and RMSE for each engine as well as
overall. All development engines belong to flight class 3, whereas engines 14 and
15 fly shorter routes, so their errors may differ from validation results.
Engine 14 contributes few windows, so an overall window average can hide its error.

## Repository Layout

The shared structure on `main` includes:

```text
dataset/                    Earlier C-MAPSS FD001 data
src/                        Earlier preprocessing and feature engineering
n_cmapss/
├── data/                   Local N-CMAPSS dataset
├── preprocessing/          Shared windowing, folds, and data loading
├── notebooks/              Dataset exploration and preprocessing checks
├── docs/                   Dataset dictionary and sensor documentation
├── tests/                  Preprocessing and loader checks
├── processed/              Generated metadata and split definitions
└── outputs/                Generated analysis outputs
```

Model-specific code, feature preparation, and experiment notebooks are
maintained in development branches and are not all available on `main`.

Large datasets and generated artifacts are excluded from Git and must be
provided or generated locally.

## Getting Started

Use Python 3.11 or newer and run commands from the repository root.

```bash
python -m venv .venv
```

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

Install the shared exploration dependencies:

```bash
python -m pip install -r n_cmapss/requirements.txt
```

Install additional packages required by the selected model or notebook.
Experiments use PyTorch for CNN/TCN, TensorFlow/Keras for LSTM,
scikit-learn for Random Forest, and XGBoost for boosted trees.
The shared requirements file does not currently cover every model branch.

Place the dataset at:

```text
n_cmapss/data/N-CMAPSS_DS02-006.h5
```

Generate and validate the shared preprocessing outputs:

```bash
python -m n_cmapss.preprocessing.run_pipeline
python -m n_cmapss.preprocessing.validate_outputs
```

These steps prepare and validate the shared data used by the team.

To train a model, switch to its development branch and follow the corresponding
training script or notebook. Check its additional dependencies, preprocessing
configuration, and experiment paths before execution.

The `main` branch does not currently provide a unified model-training command.


## Research and Analysis

Beyond aggregate model scores, our work investigates:

- Prediction errors across RUL ranges and individual engines.
- Flight phases and operating-condition effects.
- Training-data coverage at high RUL.
- Predictions beyond the training RUL range.
- Healthy-period differences and degradation trends across engines.
- Distribution differences between training and validation engines.

These analyses guide ongoing experiments with operating-condition
normalization, relative sensor changes, and historical sequence features.
They are diagnostic studies, not evidence of causal relationships or
guaranteed performance improvements.

Final model comparisons and conclusions will be updated as experiments
are completed under consistent evaluation settings.

## Documentation

- [DS02 Variable Dictionary](n_cmapss/docs/DS02_Degisken_Sozlugu.md)
- [Engine and Sensor Atlas](n_cmapss/docs/DS02_Motor_ve_Sensor_Atlasi.md)
- [N-CMAPSS Dataset Paper](https://doi.org/10.3390/data6010005)

The dataset must be obtained separately. Refer to its original source
for access and usage terms.
