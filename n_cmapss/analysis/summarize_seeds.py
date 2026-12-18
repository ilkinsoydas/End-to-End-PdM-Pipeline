import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from n_cmapss.models.train_tcn import SETUPS, build_config, build_experiment_name

RESULTS_DIR = (
    Path(__file__).resolve().parents[1] / "outputs" / "tcn" / "window_256_stride_256"
)
OUTPUT_PATH = RESULTS_DIR / "seed_summary.csv"
RUL_BINS = {
    "all": (-np.inf, np.inf),
    "0-20": (-np.inf, 20),
    "21-40": (20, 40),
    "41-60": (40, 60),
    ">=61": (60, np.inf),
}
METRICS = ["mae", "rmse", "bias"]
FOLDS = set(range(1, 7))


def find_latest_runs() -> dict[tuple[str, int], dict[int, Path]]:
    setup_by_suffix = {
        build_experiment_name(build_config(name, seed=0)).removeprefix("seed_0_"): name
        for name in SETUPS
    }
    runs = {}
    for path in RESULTS_DIR.glob("seed_*/fold_*/predictions.csv"):
        experiment = re.fullmatch(r"seed_(\d+)_(.+)", path.parents[1].name)
        run = re.fullmatch(r"fold_(\d+)_(\d{8}_\d{6}.*)", path.parent.name)
        if not experiment or not run or experiment[2] not in setup_by_suffix:
            continue
        key = (setup_by_suffix[experiment[2]], int(experiment[1]))
        candidate = (run[2], path)
        folds = runs.setdefault(key, {})
        fold = int(run[1])
        folds[fold] = max(folds.get(fold, candidate), candidate)
    return {
        key: {fold: path for fold, (_, path) in folds.items()}
        for key, folds in runs.items()
    }


def compute_metrics(errors: pd.Series) -> pd.Series:
    if errors.empty:
        return pd.Series(np.nan, index=METRICS)
    return pd.Series(
        [errors.abs().mean(), np.sqrt(errors.pow(2).mean()), errors.mean()],
        index=METRICS,
    )


def summarize_seed(predictions: pd.DataFrame) -> list[dict]:
    errors = predictions["predicted_rul"] - predictions["actual_rul"]
    rows = []
    for rul_bin, (low, high) in RUL_BINS.items():
        in_bin = (predictions["actual_rul"] > low) & (predictions["actual_rul"] <= high)
        per_engine = pd.DataFrame([
            compute_metrics(errors[in_bin & (predictions["unit"] == unit)])
            for unit in predictions["unit"].unique()
        ])
        for weighting, metrics in (
            ("window", compute_metrics(errors[in_bin])),
            ("engine", per_engine.mean(skipna=True)),
        ):
            rows.append({
                "weighting": weighting,
                "rul_bin": rul_bin,
                "n_engines": int(per_engine["mae"].notna().sum()),
                "n_windows": int(in_bin.sum()),
                **metrics,
            })
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--setups", default=",".join(SETUPS))
    parser.add_argument("--seeds", default="")
    args = parser.parse_args(argv)
    setups = {name.strip() for name in args.setups.split(",") if name.strip()}
    if setups - set(SETUPS):
        parser.error(f"Bilinmeyen setup: {sorted(setups - set(SETUPS))}")
    seeds = {int(seed) for seed in args.seeds.split(",") if seed.strip()}

    rows = []
    for (setup, seed), folds in sorted(find_latest_runs().items()):
        if setup not in setups or (seeds and seed not in seeds):
            continue
        missing = FOLDS - set(folds)
        if missing:
            print(f"Atlandı: {setup} seed={seed}, eksik fold: {sorted(missing)}")
            continue
        predictions = pd.concat(
            [pd.read_csv(folds[fold]) for fold in sorted(folds)], ignore_index=True
        )
        rows += [
            {"setup": setup, "seed": seed, **row} for row in summarize_seed(predictions)
        ]
    if not rows:
        raise SystemExit(f"Tam sonuç bulunamadı: {RESULTS_DIR}")

    summary = pd.DataFrame(rows).groupby(
        ["setup", "weighting", "rul_bin"], sort=False
    ).agg(
        n_seeds=("seed", "nunique"),
        n_engines=("n_engines", "first"),
        n_windows=("n_windows", "first"),
        **{
            f"{metric}_{stat}": (metric, stat)
            for metric in METRICS
            for stat in ("mean", "std")
        },
    ).reset_index()
    summary.to_csv(OUTPUT_PATH, index=False)

    table = summary[["setup", "weighting", "rul_bin", "n_seeds"]].copy()
    for metric in METRICS:
        table[metric] = [
            f"{mean:.2f} ± {std:.2f}"
            for mean, std in zip(summary[f"{metric}_mean"], summary[f"{metric}_std"])
        ]
    print(table.sort_values(["weighting", "rul_bin"], kind="stable").to_string(index=False))
    print(f"CSV: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
