"""Paired development-engine loss ablation. Importing this module does not train."""
import json
from pathlib import Path
import sys
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import pandas as pd
import tensorflow as tf
from openpyxl import Workbook

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from features.dl_sequences import build_sequences
from models.lstm.architectures.lstm_architectures import build_vanilla_lstm
from models.lstm.reporting.excel_report import add_table, save_report
from models.lstm.training.reproducibility import enable_determinism, reset_seed
from models.lstm.training.scaling import scale_targets, inverse_rul
from models.lstm.training.splitting import ENGINES
from preprocessing.config import OUTPUT_DIR, INPUT_DATASETS, WINDOW_SIZE, STRIDE
from preprocessing.data_loader import load_window_metadata, split_windows_by_fold
from sklearn.preprocessing import StandardScaler

LOSSES = ("MSE", "MAE", "Huber")
SEED = 42
BASE = OUTPUT_DIR / "experiments" / "loss_function_ablation"


def prepare_fold(windows, fold):
    """One shared preparation for all three losses, using five training engines."""
    train, val = split_windows_by_fold(windows, fold)
    motor = ENGINES[fold - 1]
    assert {w.unit for w in train} == set(ENGINES) - {motor}
    assert {w.unit for w in val} == {motor}
    assert len(train) + len(val) == len(windows)
    x, y = build_sequences(train)
    xv, yv = build_sequences(val)
    assert x.shape[1:] == xv.shape[1:] == (256, 18)
    scaler = StandardScaler()
    xs = scaler.fit_transform(x.reshape(-1, 18)).reshape(x.shape).astype("float32")
    vs = scaler.transform(xv.reshape(-1, 18)).reshape(xv.shape).astype("float32")
    assert scaler.n_samples_seen_ == len(train) * WINDOW_SIZE
    ys, vy, mu, sd = scale_targets(y, yv)
    return xs, ys, vs, vy, yv, mu, sd


def objective(name):
    if name == "Huber":
        return tf.keras.losses.Huber(delta=1.0)
    return {"MSE": "mse", "MAE": "mae"}[name]


def fit_variant(data, name):
    xs, ys, vs, vy, yv, mu, sd = data
    reset_seed(SEED)
    model = build_vanilla_lstm(units=32, dropout=0.2)
    model.compile(optimizer="adam", loss=objective(name), metrics=["mae"])
    stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_mae", mode="min", patience=5, restore_best_weights=True
    )
    start = perf_counter()
    history = model.fit(
        xs, ys, validation_data=(vs, vy), epochs=50, batch_size=64,
        shuffle=True, callbacks=[stop], verbose=0
    ).history
    seconds = perf_counter() - start
    pred = inverse_rul(model.predict(vs, verbose=0).ravel(), mu, sd)
    assert pred.shape == yv.shape
    mae = float(np.mean(np.abs(yv - pred)))
    rmse = float(np.sqrt(np.mean((yv - pred) ** 2)))
    np.testing.assert_allclose(mae, min(history["val_mae"]) * sd, rtol=1e-5)
    return dict(loss=name, seed=SEED, mae=mae, rmse=rmse, training_seconds=seconds,
                best_epoch=int(np.argmin(history["val_mae"])) + 1,
                train_windows=len(xs), validation_windows=len(vs),
                train_rul_mean=mu, train_rul_std=sd, history=history)


def run_experiment():
    if not __debug__:
        raise RuntimeError("Enable split assertions")
    assert INPUT_DATASETS == ("W_dev", "X_s_dev")
    assert (WINDOW_SIZE, STRIDE) == (256, 1024)
    windows = load_window_metadata()
    assert {w.unit for w in windows} == set(ENGINES)
    last = {}
    for w in windows:
        key = w.unit, w.cycle
        assert w.end_row - w.start_row == WINDOW_SIZE
        if key in last:
            assert w.start_row - last[key] == STRIDE
        last[key] = w.start_row
    enable_determinism()
    BASE.mkdir(parents=True, exist_ok=True)
    dest = Path(mkdtemp(prefix="seed42_", dir=BASE))
    print(dest, flush=True)
    for fold, motor in enumerate(ENGINES, 1):
        data = prepare_fold(windows, fold)
        for name in LOSSES:
            result = fit_variant(data, name)
            result.update(fold=fold, motor=motor, train_engines=sorted(set(ENGINES)-{motor}))
            with (dest / f"fold{fold}_{name}.json").open("x", encoding="utf8") as out:
                json.dump(result, out, allow_nan=False, indent=2)
            print("RESULT", motor, name, result["mae"], result["rmse"], flush=True)
    return dest


def load_results(dest):
    records = []
    for fold, motor in enumerate(ENGINES, 1):
        for name in LOSSES:
            r = json.loads((Path(dest) / f"fold{fold}_{name}.json").read_text())
            assert (r["seed"], r["motor"], r["loss"], r["fold"]) == (42, motor, name, fold)
            assert r["train_engines"] == sorted(set(ENGINES)-{motor})
            assert r["best_epoch"] == np.argmin(r["history"]["val_mae"]) + 1
            records.append(r)
    return pd.DataFrame(records)


def aggregate(df):
    return df.groupby("loss")[["mae", "rmse", "training_seconds", "best_epoch"]].agg(
        ["mean", "std"]).loc[list(LOSSES)]


def motor_table(df, metric):
    return df.pivot(index="motor", columns="loss", values=metric)[list(LOSSES)]


def comparison_chart(sheet, source, anchor, title, unit):
    from openpyxl.chart import BarChart, Reference
    chart = BarChart()
    chart.type, chart.grouping = "col", "clustered"
    chart.title, chart.y_axis.title, chart.x_axis.title = title, unit, "Doğrulama motoru"
    chart.width, chart.height = 19, 10
    chart.legend.position = "b"
    chart.y_axis.scaling.min = 0
    chart.visible_cells_only = False
    chart.add_data(Reference(source, min_col=2, max_col=4, min_row=4, max_row=10),
                   titles_from_data=True)
    chart.set_categories(Reference(source, min_col=1, min_row=5, max_row=10))
    for series, color in zip(chart.series, ("214964", "BC581B", "008076")):
        series.graphicalProperties.solidFill = color
    sheet.add_chart(chart, anchor)


def write_report(dest):
    """Read only the completed fold records. Never run training here."""
    dest = Path(dest)
    df = load_results(dest)
    stats = aggregate(df)
    book = Workbook()
    book.remove(book.active)
    num, pct = "0.000", '0.00%;[Red]-0.00%;0.00%'
    rows = []
    for name in LOSSES:
        row = stats.loc[name].tolist()
        reductions = [1 - stats.at[name, (k, "mean")] / stats.at["MSE", (k, "mean")]
                      for k in ("mae", "rmse")]
        rows.append([name, *row, *reductions])
    summary = add_table(book, "Özet", "Vanilla LSTM   |   Kayıp fonksiyonu karşılaştırması",
        "Seed 42  •  Altı motor eşit ağırlıklı  •  SS örnek standart sapmasıdır. Yüzdeler yeni MSE ortalamasına göre hata azalmasıdır.",
        ["Kayıp","MAE","MAE SS","RMSE","RMSE SS","Süre (sn)","Süre SS","Epoch¹","Epoch¹ SS",
         "MAE azalma","RMSE azalma"], [15]*11, rows,
        {**dict.fromkeys(range(2,10),num),10:pct,11:pct})
    summary["A9"] = "¹ En iyi epoch, doğrulama MAE değerinin en düşük olduğu eğitim adımıdır."
    summary.merge_cells("A9:K9")
    summary["A10"] = "MAE ve RMSE çevrim cinsindendir. Süre yalnızca model.fit çağrısını kapsar."
    summary.merge_cells("A10:K10")
    plots = book.create_sheet("Grafikler")
    plots.sheet_view.showGridLines = False
    plots.sheet_view.zoomScale = 70
    for i,(key, label, unit) in enumerate([
        ("mae","MAE","Çevrim"), ("rmse","RMSE","Çevrim"),
        ("training_seconds","Süre","Saniye"), ("best_epoch","En iyi epoch","Epoch")]):
        tab = motor_table(df,key)
        ws = add_table(book,label,f"Motor bazında {label}   |   {unit}",
            "Azalma = 1 − alternatif / MSE. Negatif yüzde artışı gösterir. Süre ve epoch farkları tek başına başarı ölçütü değildir.",
            ["Motor",*LOSSES,"MAE kaybı • azalma","Huber • azalma"],
            [14,18,18,18,26,24],
            [[m,*r,1-r.MAE/r.MSE,1-r.Huber/r.MSE] for m,r in tab.iterrows()],
            {**dict.fromkeys((2,3,4),"0" if i==3 else num),5:pct,6:pct})
        comparison_chart(plots,ws,("A1","O1","A23","O23")[i],label,unit)
    details, curves = [], []
    for r in df.itertuples():
        h = r.history
        details.append([r.fold,r.motor,r.loss,r.mae,r.rmse,r.best_epoch,len(h["loss"]),
                        r.training_seconds,r.train_rul_mean,r.train_rul_std])
        for j, v in enumerate(h["val_mae"]):
            curves.append([r.motor,r.loss,j+1,h["loss"][j],h["val_loss"][j],
                           h["mae"][j]*r.train_rul_std,v*r.train_rul_std,
                           "En iyi" if j+1 == r.best_epoch else ""])
    add_table(book,"Koşular","18 eğitim   |   En iyi ağırlıklar",
        "Katsayılar yalnızca beş eğitim motorundan gelir. Süre saniye, RUL ve hatalar çevrim cinsindendir.",
        ["Fold","Motor","Kayıp","MAE","RMSE","En iyi epoch","Toplam epoch","Süre","RUL ort.","RUL SS"],
        [12]*5+[17]*5,details,dict.fromkeys((4,5,8,9,10),num))
    add_table(book,"Geçmiş","Eğitim geçmişi   |   Standart hedefler",
        "Kayıp sütunları her fonksiyonun kendi ölçeğindedir. Modelleri karşılaştırmak için çevrime dönüştürülmüş MAE sütunlarını kullanın.",
        ["Motor","Kayıp","Epoch","Eğitim kaybı","Doğrulama kaybı","Eğitim MAE","Doğrulama MAE","Seçim"],
        [13,14,12,19,22,19,22,14],curves,dict.fromkeys(range(4,8),"0.000000"))
    add_table(book,"Ayrımlar","Geliştirme motorları   |   5 + 1",
        "Aynı motor hem erken durdurmada hem de performans ölçümünde kullanılır.",
        ["Fold","Eğitim motorları","Doğrulama motoru","Eğitim penceresi","Doğrulama penceresi"],
        [12,31,23,22,25],[[r.fold,", ".join(map(str,r.train_engines)),r.motor,
                           r.train_windows,r.validation_windows] for r in df[df.loss=="MSE"].itertuples()])
    add_table(book,"Yöntem","Deney koşulları ve yorum sınırları",
        "Arşiv kaynağı: archive/LSTM_Experiments.ipynb • Vanilla LSTM, 32 birim",
        ["Konu","Açıklama"],[28,100],[
        ("Referans","Arşivde val_loss ile MAE 4,750 ve RMSE 6,613. Burada üç kayıp için de val_mae izlenir. Referans yeniden eğitilen MSE modelidir."),
        ("Girdi","256 × 18 • Kayma 1024 • StandardScaler yalnızca eğitim zaman adımlarına uyarlanır."),
        ("Ağ","LSTM 32 • Dropout 0,2 • Dense 32 ReLU • Doğrusal çıkış"),
        ("Optimizasyon","Adam 0,001 • Batch 64 • En fazla 50 epoch • Sabır 5 • En iyi ağırlıklara dönüş • Her koşuda seed 42"),
        ("Kayıp","MSE, MAE ve Huber (δ = 1 standart RUL birimi). Eğitim RUL ortalaması ve SS ile dönüşüm yapılır."),
        ("Yorum","Aynı doğrulama motoru epoch seçimine katılır. Tek seed ve örtüşen eğitim grupları nedeniyle sonuçlar betimseldir. Bağımsız test yapılmadı.")])
    path = ROOT / "reports" / "loss_function" / f"loss_function_ablation_{dest.name}.xlsx"
    return save_report(book,path)


if __name__ == "__main__":
    print(write_report(run_experiment()))


