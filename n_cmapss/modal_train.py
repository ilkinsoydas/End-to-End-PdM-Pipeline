from pathlib import Path, PurePosixPath
from n_cmapss.preprocessing.config import WINDOW_SIZE, STRIDE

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

window_directory = f"window_{WINDOW_SIZE}_stride_{STRIDE}"

for filename in ("window_metadata.csv", "split_folds.json"):
    image = image.add_local_file(
        LOCAL_PACKAGE / "processed" / window_directory / filename,
        f"{REMOTE_PACKAGE}/processed/{window_directory}/{filename}",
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
    assert window_directory == f"window_{WINDOW_SIZE}_stride_{STRIDE}"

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

    assert features.shape == (WINDOW_SIZE, 18)

    return {
        "dataset": str(DATA_PATH),
        "W_dev_shape": data_shape,
        "window_count": len(windows),
        "train_units": sorted(train_units),
        "validation_units": sorted(validation_units),
        "input_shape": features.shape,
        "training_module": train_tcn.__name__,
        "validate_only": {
            name: train_tcn.build_config(name).validate_only
            for name in train_tcn.SETUPS
        },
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
        DEFAULT_SETUP,
        build_config,
        build_model_config,
        evaluate,
        get_device,
        train_one_epoch,
    )

    config = build_config(DEFAULT_SETUP)
    torch.manual_seed(config.seed)

    device = get_device()
    assert device.type == "cuda", "CUDA cihazı seçilemedi."
    input_channels = (
        32 if config.include_raw_sensors else 18
    ) + config.include_t50_minus_t48 + config.include_t30_minus_t24

    model = TCNRegressor(**build_model_config(input_channels, config)).to(device)

    features = torch.randn(64, input_channels, WINDOW_SIZE)
    targets = torch.rand(64) * 80

    loader = DataLoader(
        TensorDataset(features, targets),
        batch_size=64,
        shuffle=False,
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    train_loss = train_one_epoch(
        model, loader, optimizer, criterion, device, config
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
def train_remote_fold(setup_name: str, seed: int, fold_number: int) -> str:
    import json
    import platform

    import joblib
    import sklearn
    import torch

    from n_cmapss.models import train_tcn

    assert 1 <= fold_number <= 6
    config = train_tcn.build_config(setup_name, seed)
    validate_only = config.validate_only
    use_hbn = config.use_hbn
    use_ocn = config.use_ocn
    
    if not validate_only:
        assert train_tcn.get_device().type == "cuda"

    output_root = Path(REMOTE_PACKAGE) / "outputs"
    required_files = (
        ("preprocessing.joblib", "execution_environment.json")
        if validate_only else RESULT_FILES
    )

    try:
        run_dir = train_tcn.train_fold(fold_number, config)
        preprocessing = joblib.load(run_dir / "preprocessing.joblib")
        reference_model = preprocessing["reference_model"]
        environment = {
            "platform": "modal",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "sklearn_version": sklearn.__version__,
            "fold": fold_number,
            "validation_only": validate_only,
            "normalization": (
                "ocn_hbn" if use_ocn and use_hbn
                else "healthy_baseline" if use_hbn
                else "operating_condition" if use_ocn
                else "none"
            ),
            "initial_flights": config.initial_flights if use_hbn else None,
            "degree": (
                reference_model.named_steps["polynomial_features"].degree
                if reference_model is not None else None
            ),
            "alpha": (
                reference_model.named_steps["ridge"].alpha
                if reference_model is not None else None
            ),
            "setup": setup_name,
            "seed": config.seed,
            "pooling": config.pooling,
            "use_temporal_attention": config.pooling == "attention",
            "training_loss": config.loss_type,
            "critical_rul_threshold": config.critical_rul_threshold,
            "critical_rul_weight": (
                None if config.loss_type == "asymmetric_mse"
                else config.critical_rul_weight if config.loss_type == "weighted_mse"
                else 1.0
            ),
            "critical_underestimation_weight": (
                config.critical_underestimation_weight
                if config.loss_type == "asymmetric_mse" else None
            ),
            "critical_overestimation_weight": (
                config.critical_overestimation_weight
                if config.loss_type == "asymmetric_mse" else None
            ),
            "include_raw_sensors": preprocessing.get("include_raw_sensors", False),
            "include_t50_minus_t48": config.include_t50_minus_t48,
            "include_t30_minus_t24": config.include_t30_minus_t24,
            "input_channels": int(
                preprocessing["standard_scaler"].n_features_in_
            ),
            "feature_names": preprocessing["feature_names"],
            "window_size": train_tcn.WINDOW_SIZE,
            "stride": train_tcn.STRIDE,
        }
        (run_dir / "execution_environment.json").write_text(
            json.dumps(environment, indent=2),
            encoding="utf-8",
        )

        for filename in required_files:
            if not (run_dir / filename).is_file():
                raise RuntimeError(f"Eksik sonuç dosyası: {filename}")

        run_path = run_dir.relative_to(output_root).as_posix()
    except Exception as error:
        raise RuntimeError(
            f"{setup_name} seed={seed} fold={fold_number}: {error}"
        ) from error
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

    required_files = (
        ("preprocessing.joblib", "execution_environment.json")
        if relative_path.parent.name.startswith("validation_only_")
        else RESULT_FILES
    )
    for filename in required_files:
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
def main(
    fold: int = 0,
    download_run: str = "",
    setups: str = "",
    seeds: str = "42,123,2026,7,999",
    max_containers: int = 6,
):
    if not 0 <= fold <= 6:
        raise ValueError("Tüm fold'lar için 0, tek fold için 1–6 kullan.")
    if download_run and fold != 0:
        raise ValueError("fold ve download_run birlikte kullanılamaz.")

    if download_run:
        results = [download_run]
    else:
        if not setups.strip(" ,"):
            raise ValueError("--setups zorunlu, örn. --setups wmse_w2,raw32 (seçenekler: train_tcn.SETUPS).")
        seed_values = list(dict.fromkeys(int(seed) for seed in seeds.split(",")))
        validate_only_by_setup = check_environment.remote()["validate_only"]
        setup_names = list(dict.fromkeys(
            name.strip() for name in setups.split(",") if name.strip()
        ))
        unknown = set(setup_names) - set(validate_only_by_setup)
        if unknown:
            raise ValueError(f"Bilinmeyen setup: {sorted(unknown)}")
        validate_only = all(validate_only_by_setup[name] for name in setup_names)

        remote_function = train_remote_fold.with_options(
            max_containers=max_containers,
            gpu=None if validate_only else "L4",
        )
        print(
            "Mod: CPU doğrulaması" if validate_only else "Mod: L4 eğitimi",
            flush=True,
        )
        from n_cmapss.models.train_tcn import build_config, build_experiment_name

        try:
            entries = results_volume.listdir(f"tcn/{window_directory}", recursive=True)
        except modal.exception.NotFoundError:
            entries = []
        completed = {
            (parts[-3], parts[-2].split("_")[1])
            for parts in (PurePosixPath(entry.path).parts for entry in entries)
            if len(parts) >= 3 and parts[-1] == "metrics.csv"
            and parts[-2].startswith("fold_")
        }
        folds = range(1, 7) if fold == 0 else [fold]
        jobs = []
        for name in setup_names:
            for seed in seed_values:
                experiment_name = build_experiment_name(build_config(name, seed))
                for fold_number in folds:
                    if (experiment_name, str(fold_number)) in completed:
                        print(f"skip: {name} seed={seed} fold={fold_number}", flush=True)
                    else:
                        jobs.append((name, seed, fold_number))
        results = remote_function.starmap(
            jobs,
            order_outputs=False,
            return_exceptions=True,
        )

    failures = []
    for result in results:
        if isinstance(result, Exception):
            message = f"Fold işlemi başarısız: {result}"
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
