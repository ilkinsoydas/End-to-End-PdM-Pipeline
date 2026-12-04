from pathlib import Path, PurePosixPath

import modal


LOCAL_PACKAGE = Path(__file__).resolve().parent
REMOTE_PACKAGE = "/workspace/n_cmapss"
RESULT_FILES = (
    "best_model.pt",
    "preprocessing.joblib",
    "history.csv",
    "predictions.csv",
    "metrics.csv",
    "execution_environment.json",
)

app = modal.App("ncmapss-tcn")

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install(
        "torch==2.14.1",
        "numpy==2.5.4",
        "scipy==1.18.1",
        "scikit-learn==1.9.1",
        "h5py==3.16.0",
        "joblib==1.6.0",
    )
    .env({"PYTHONPATH": "/workspace"})
    .add_local_file(
        LOCAL_PACKAGE / "__init__.py",
        f"{REMOTE_PACKAGE}/__init__.py",
    )
)

for directory in ("models", "features", "preprocessing"):
    image = image.add_local_dir(
        LOCAL_PACKAGE / directory,
        f"{REMOTE_PACKAGE}/{directory}",
        ignore=["**/__pycache__/**", "**/*.pyc"],
    )

for filename in ("window_metadata.csv", "split_folds.json"):
    image = image.add_local_file(
        LOCAL_PACKAGE / "processed/window_256_stride_256" / filename,
        f"{REMOTE_PACKAGE}/processed/window_256_stride_256/{filename}",
    )

data_volume = modal.Volume.from_name(
    "ncmapss-data",
    environment_name="main",
)

results_volume = modal.Volume.from_name(
    "ncmapss-results",
    environment_name="main",
    create_if_missing=True,
    version=2,
)


@app.function(
    image=image,
    volumes={
        f"{REMOTE_PACKAGE}/data": data_volume.with_mount_options(
            read_only=True
        ),
    },
    timeout=300,
)
def check_environment() -> dict:
    import h5py

    from n_cmapss.models import train_tcn
    from n_cmapss.preprocessing.config import DATA_PATH, WINDOW_SIZE, STRIDE
    from n_cmapss.preprocessing.data_loader import (
        NCmapssDataLoader,
        load_feature_names,
        load_window_metadata,
        split_windows_by_fold,
    )

    assert DATA_PATH.is_file()
    assert WINDOW_SIZE == 256 and STRIDE == 256

    windows = load_window_metadata()
    train_windows, validation_windows = split_windows_by_fold(
        windows,
        fold_number=1,
    )

    train_units = {window.unit for window in train_windows}
    validation_units = {window.unit for window in validation_windows}
    assert train_units.isdisjoint(validation_units)

    feature_names = load_feature_names()
    assert feature_names[:4] == ["alt", "Mach", "TRA", "T2"]
    assert len(feature_names) == 18

    with h5py.File(DATA_PATH, "r") as h5_file:
        data_shape = h5_file["W_dev"].shape

    with NCmapssDataLoader() as loader:
        features, _ = loader.load_window(train_windows[0])

    assert features.shape == (256, 18)

    return {
        "dataset": str(DATA_PATH),
        "W_dev_shape": data_shape,
        "window_count": len(windows),
        "train_units": sorted(train_units),
        "validation_units": sorted(validation_units),
        "input_shape": features.shape,
        "training_module": train_tcn.__name__,
    }


@app.function(
    image=image,
    gpu="L4",
    max_containers=1,
    scaledown_window=2,
    timeout=180,
)
def check_gpu() -> dict:
    import math

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from n_cmapss.models.tcn_model import TCNRegressor
    from n_cmapss.models.train_tcn import (
        evaluate,
        get_device,
        train_one_epoch,
    )

    torch.manual_seed(42)

    device = get_device()
    assert device.type == "cuda", "CUDA cihazı seçilemedi."

    model = TCNRegressor(
        input_channels=18,
        channels=(32, 32, 64, 64, 64, 64, 64),
        kernel_size=3,
        dropout=0.01,
    ).to(device)

    features = torch.randn(64, 18, 256)
    targets = torch.rand(64) * 80

    loader = DataLoader(
        TensorDataset(features, targets),
        batch_size=64,
        shuffle=False,
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    train_loss = train_one_epoch(
        model, loader, optimizer, criterion, device
    )
    evaluation_loss = evaluate(
        model, loader, criterion, device
    )

    assert math.isfinite(train_loss)
    assert math.isfinite(evaluation_loss)

    with torch.no_grad():
        predictions = model(features.to(device))

    assert predictions.shape == (64,)
    assert torch.isfinite(predictions).all().item()

    return {
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "input_shape": tuple(features.shape),
        "output_shape": tuple(predictions.shape),
        "forward_backward_check": "başarılı",
    }


@app.function(
    image=image,
    gpu="L4",
    cpu=2,
    memory=8192,
    volumes={
        f"{REMOTE_PACKAGE}/data": data_volume.with_mount_options(
            read_only=True
        ),
        f"{REMOTE_PACKAGE}/outputs": results_volume,
    },
    max_containers=6,
    scaledown_window=2,
    timeout=3600,
    retries=0,
)
def train_remote_fold(fold_number: int) -> str:
    import json
    import platform

    import sklearn
    import torch

    from n_cmapss.models import train_tcn

    assert 1 <= fold_number <= 6
    assert train_tcn.get_device().type == "cuda"
    assert train_tcn.USE_OPERATING_CONDITION_NORMALIZATION
    assert not train_tcn.VALIDATE_ONLY

    output_root = Path(REMOTE_PACKAGE) / "outputs"
    experiment_dir = (
        output_root / "tcn/window_256_stride_256"
        / "seed_42_ocn_degree_2_alpha_10"
    )
    previous_runs = set(experiment_dir.glob(f"fold_{fold_number}_*"))

    try:
        train_tcn.train_fold(fold_number)

        new_runs = set(experiment_dir.glob(f"fold_{fold_number}_*")) - previous_runs
        if len(new_runs) != 1:
            raise RuntimeError("Yeni fold sonuç klasörü belirlenemedi.")
        run_dir = new_runs.pop()

        environment = {
            "platform": "modal",
            "gpu": torch.cuda.get_device_name(0),
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "sklearn_version": sklearn.__version__,
            "fold": fold_number,
            "degree": 2,
            "alpha": 10.0,
            "seed": 42,
        }
        (run_dir / "execution_environment.json").write_text(
            json.dumps(environment, indent=2),
            encoding="utf-8",
        )

        for filename in RESULT_FILES:
            if not (run_dir / filename).is_file():
                raise RuntimeError(f"Eksik sonuç dosyası: {filename}")

        run_path = run_dir.relative_to(output_root).as_posix()
    finally:
        results_volume.commit()

    print(f"Kalıcı sonuç: ncmapss-results/{run_path}", flush=True)
    return run_path


def download_results(run_path: str) -> Path:
    relative_path = PurePosixPath(run_path)
    if (
        relative_path.is_absolute()
        or ".." in relative_path.parts
        or not relative_path.parts
        or relative_path.parts[0] != "tcn"
    ):
        raise ValueError("Volume içindeki tcn/ ile başlayan sonuç yolunu kullan.")

    local_dir = LOCAL_PACKAGE / "outputs" / relative_path
    local_dir.mkdir(parents=True, exist_ok=True)

    for filename in RESULT_FILES:
        destination = local_dir / filename
        partial = destination.with_name(destination.name + ".part")
        remote_path = (relative_path / filename).as_posix()

        with partial.open("wb") as file:
            for chunk in results_volume.read_file(remote_path):
                file.write(chunk)

        partial.replace(destination)
        print(f"İndirildi: {destination}", flush=True)

    return local_dir


@app.local_entrypoint()
def main(fold: int = 0, download_run: str = ""):
    if not 0 <= fold <= 6:
        raise ValueError("Tüm fold'lar için 0, tek fold için 1–6 kullan.")
    if download_run and fold != 0:
        raise ValueError("fold ve download_run birlikte kullanılamaz.")

    if download_run:
        results = [download_run]
    elif fold == 0:
        results = train_remote_fold.map(
            range(1, 7),
            order_outputs=False,
            return_exceptions=True,
        )
    else:
        results = [train_remote_fold.remote(fold)]

    failures = []
    for result in results:
        if isinstance(result, Exception):
            message = f"Eğitim başarısız: {result}"
            failures.append(message)
            print(message, flush=True)
            continue

        print(f"Volume sonuç yolu: {result}", flush=True)
        try:
            local_dir = download_results(result)
        except Exception as error:
            message = f"İndirme başarısız: {result} | {error}"
            failures.append(message)
            print(message, flush=True)
            continue

        print(f"Sonuçlar lokal bilgisayara kaydedildi: {local_dir}", flush=True)

    if failures:
        raise RuntimeError("\n".join(failures))
