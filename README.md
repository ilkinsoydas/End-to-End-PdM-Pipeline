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
Model inputs are drawn from `W_dev` and `X_s_dev`.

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
