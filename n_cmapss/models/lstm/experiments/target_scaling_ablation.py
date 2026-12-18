"""Paired Vanilla LSTM target scaling experiment on development engines."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.lstm.training.reproducibility import enable_determinism
from models.lstm.training.scaling import scale_features
from models.lstm.training.splitting import split_engines
from models.lstm.training.trainer import run_variant
from models.lstm.reporting.excel_report import write_target_scaling_report
from features.dl_sequences import build_sequences
from preprocessing.config import OUTPUT_DIR, STRIDE, WINDOW_SIZE
from preprocessing.data_loader import load_window_metadata, split_windows_by_fold

RESULTS = OUTPUT_DIR / "experiments" / "target_scaling_ablation"


def partition(fold):
    windows = load_window_metadata()
    assert (WINDOW_SIZE, STRIDE) == (256, 1024)
    pool, outer = split_windows_by_fold(windows, fold)
    return split_engines(windows, pool, outer, fold, window_size=WINDOW_SIZE, stride=STRIDE)


def prepare(groups):
    return scale_features(*map(build_sequences, groups))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to keep assertions enabled.")
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be an unsigned 32-bit integer.")
    enable_determinism()
    groups = partition(args.fold)
    data = prepare(groups)
    RESULTS.mkdir(parents=True, exist_ok=True)
    dest = Path(mkdtemp(prefix=f"fold{args.fold}_seed{args.seed}_", dir=RESULTS))
    print(dest, flush=True)
    for flag in (False, True):
        result = run_variant(data, args.seed, SCALE_TARGET=flag)
        result.update(fold=args.fold, seed=args.seed,
                      train_engines=sorted({w.unit for w in groups[0]}),
                      inner_engine=groups[1][0].unit, outer_engine=groups[2][0].unit)
        with (dest / f"scale_target_{flag}.json").open("x", encoding="utf-8") as out:
            json.dump(result, out, indent=2, allow_nan=False)
    report = write_target_scaling_report(dest.glob("scale_target_*.json"))
    print(f"Excel raporu: {report}", flush=True)


if __name__ == "__main__":
    main()
