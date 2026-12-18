"""Controlled 18 vs 20 channel Vanilla LSTM comparison, development engines only."""
from pathlib import Path
import sys
import json
from tempfile import mkdtemp
from time import perf_counter

import h5py
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.config import DATA_PATH, INPUT_DATASETS, STRIDE, WINDOW_SIZE
from preprocessing.data_loader import load_window_metadata, split_windows_by_fold
from preprocessing.discover_flights import discover_flights
from models.lstm.training.splitting import ENGINES
from models.lstm.training.scaling import scale_targets, inverse_rul

BASE = ROOT / "processed/experiments/t50_t48_temporal"
SENSORS = ["T50", "T48"]
PAST = ["past_T50", "past_T48"]


def flight_means():
    """Use all samples within each completed flight, including gaps between windows."""
    flights = discover_flights()
    assert {f.unit for f in flights} == set(ENGINES)
    with h5py.File(DATA_PATH, "r") as h:
        names = [x.decode().strip() for x in h["X_s_var"][:]]
        data = h["X_s_dev"]
        values = {s: data[:, names.index(s)] for s in SENSORS}
    rows = [(f.unit, f.cycle, *[values[s][f.start_row:f.end_row].mean(dtype=np.float64)
                              for s in SENSORS]) for f in flights]
    return pd.DataFrame(rows, columns=["unit", "cycle", *SENSORS])


def previous_flights(frame):
    """Shift before rolling. Keep the first flight missing until train-only scaling."""
    f = frame.sort_values(["unit", "cycle"]).reset_index(drop=True).copy()
    assert not f.duplicated(["unit", "cycle"]).any()
    assert np.isfinite(f[SENSORS]).all().all()
    groups = f.groupby("unit", sort=False)
    f["count"] = groups.cumcount().clip(upper=5)
    f[PAST] = groups[SENSORS].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    assert f[PAST].isna().eq(f["count"].eq(0), axis=0).all().all()
    return f


def check_causality(frame):
    """Check all prefixes against explicit slices and perturb every engine."""
    f = previous_flights(frame)
    for unit, g in f.groupby("unit"):
        x = g[SENSORS].to_numpy()
        expected = [x[max(0, i-5):i].mean(axis=0) for i in range(1, len(x))]
        np.testing.assert_allclose(g[PAST].iloc[1:], expected, atol=1e-9)
        for cut in (0, len(g)//2, len(g)-1):
            changed = f[["unit", "cycle", *SENSORS]].copy()
            mask = (f.unit == unit) & (f.cycle >= g.cycle.iloc[cut])
            changed.loc[mask, SENSORS] += 10000.
            after = previous_flights(changed)
            keep = (f.unit != unit) | (f.cycle <= g.cycle.iloc[cut])
            pd.testing.assert_frame_equal(f.loc[keep, PAST], after.loc[keep, PAST], check_exact=True)
            if cut+1 < len(g):
                assert after.loc[g.index[cut+1], PAST].ne(f.loc[g.index[cut+1], PAST]).all()
    return len(f), f.unit.nunique()*3


def scale_history(history, train):
    """Fit on observed training windows only. No-history maps to neutral z=0."""
    observed = np.isfinite(history).all(axis=1)
    assert np.array_equal(observed, np.isfinite(history).any(axis=1))
    scaler = StandardScaler().fit(history[train & observed])
    output = np.zeros(history.shape, dtype=np.float32)
    output[observed] = scaler.transform(history[observed])
    assert scaler.n_samples_seen_ == (train & observed).sum()
    return output, scaler


def append_history(x, z):
    extra = np.broadcast_to(z[:, None, :], (*x.shape[:2], 2))
    return np.concatenate((x, extra), axis=2)


def fit_variant(x, train, val, y, z, variant):
    import tensorflow as tf
    from models.lstm.architectures.lstm_architectures import build_vanilla_lstm
    from models.lstm.training.reproducibility import reset_seed

    inputs = x if variant == "A" else append_history(x, z)
    xt, xv = inputs[train], inputs[val]
    yt, yv, mu, sd = scale_targets(y[train], y[val])
    reset_seed(42)
    model = build_vanilla_lstm(units=32, dropout=0.2, n_features=xt.shape[-1])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                             restore_best_weights=True)
    start = perf_counter()
    h = model.fit(xt, yt, validation_data=(xv, yv), epochs=50, batch_size=64,
                  shuffle=True, callbacks=[stop], verbose=0).history
    seconds = perf_counter() - start
    pred = inverse_rul(model.predict(xv, verbose=0).ravel(), mu, sd)
    err = y[val] - pred
    assert err.ndim == 1
    rmse = float(np.sqrt(np.mean(err**2)))
    np.testing.assert_allclose(rmse, np.sqrt(min(h["val_loss"]))*sd, rtol=1e-5)
    return dict(variant=variant, channels=xt.shape[-1], seed=42, history=h,
                mae=float(np.mean(np.abs(err))), rmse=rmse, training_seconds=seconds,
                best_epoch=int(np.argmin(h["val_loss"]))+1, target_mean=mu, target_std=sd)


def run_experiment():
    from features.dl_sequences import build_sequences
    from models.lstm.training.reproducibility import enable_determinism
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    assert (WINDOW_SIZE, STRIDE, INPUT_DATASETS) == (256, 1024, ("W_dev", "X_s_dev"))
    windows = load_window_metadata()
    assert {w.unit for w in windows} == set(ENGINES)
    flights = discover_flights()
    expected = [(f.unit, f.cycle, start, start+256) for f in flights
                for start in range(f.start_row, f.end_row-255, 1024)]
    assert expected == [(w.unit, w.cycle, w.start_row, w.end_row) for w in windows]
    raw = flight_means()
    print("Leakage checks:", check_causality(raw), flush=True)
    features = previous_flights(raw)
    keys = [(w.unit, w.cycle) for w in windows]
    history = features.set_index(["unit","cycle"]).loc[keys, PAST].to_numpy()
    assert history.shape == (len(windows), 2)
    units = np.array([w.unit for w in windows])
    enable_determinism()
    x, y = build_sequences(windows)
    BASE.mkdir(parents=True, exist_ok=True)
    dest = Path(mkdtemp(prefix="seed42_", dir=BASE))
    print(dest, flush=True)
    features.to_csv(dest/"flights.csv", index=False)
    for fold, motor in enumerate(ENGINES, 1):
        tr, va = split_windows_by_fold(windows, fold)
        train, val = units != motor, units == motor
        assert {w.unit for w in tr} == set(ENGINES)-{motor}
        assert {w.unit for w in va} == {motor}
        assert (len(tr),len(va)) == (train.sum(),val.sum())
        scaler = StandardScaler().fit(x[train].reshape(-1,18))
        assert scaler.n_samples_seen_ == train.sum()*256
        xs = scaler.transform(x.reshape(-1,18)).reshape(x.shape)
        z, hs = scale_history(history, train)
        for variant in ("A","B"):
            r = fit_variant(xs, train, val, y, z, variant)
            r.update(fold=fold, motor=motor, train_windows=len(tr), val_windows=len(va),
                     history_mean=hs.mean_.tolist(), history_std=hs.scale_.tolist())
            with (dest/f"fold{fold}_{variant}.json").open("x") as stream:
                json.dump(r,stream,allow_nan=False,indent=2)
            print("RESULT",motor,variant,r["mae"],r["rmse"],flush=True)
    return dest


def load_results(dest):
    records = []
    for fold, motor in enumerate(ENGINES, 1):
        for variant in ("A", "B"):
            r = json.loads((Path(dest)/f"fold{fold}_{variant}.json").read_text())
            assert (r["motor"], r["fold"], r["seed"], r["variant"]) == (motor, fold, 42, variant)
            assert r["channels"] == (18 if variant == "A" else 20)
            assert r["best_epoch"] == np.argmin(r["history"]["val_loss"])+1
            records.append(r)
    df = pd.DataFrame(records)
    for key in ["target_mean", "target_std", "train_windows", "val_windows"]:
        assert df.groupby("motor")[key].nunique().eq(1).all()
    return df


def compare(df, metric):
    t = df.pivot(index="motor", columns="variant", values=metric)[["A","B"]]
    t["delta"] = t.A - t.B
    t["reduction"] = t.delta/t.A
    return t


def write_report(dest):
    from openpyxl import Workbook
    from models.lstm.reporting.excel_report import add_table, add_chart, save_report
    dest = Path(dest)
    df = load_results(dest)
    f = pd.read_csv(dest/"flights.csv")
    flights, tests = check_causality(f)
    np.testing.assert_allclose(previous_flights(f)[PAST], f[PAST], equal_nan=True)
    book = Workbook()
    book.remove(book.active)
    num, pct = '0.000', '0.00%;[Red]-0.00%;0.00%'
    metrics = ["mae","rmse","training_seconds","best_epoch"]
    labels = ["MAE","RMSE","Eğitim süresi","En iyi epoch"]
    units = ["Çevrim","Çevrim","Saniye","Epoch"]
    rows = []
    for k, label, unit in zip(metrics, labels, units):
        t = compare(df,k)
        rows.append([label,unit,t.A.mean(),t.B.mean(),t.A.std(),t.B.std(),
                     t.delta.mean()/t.A.mean(), int((t.B<t.A).sum())])
    add_table(book,"Özet","Vanilla LSTM  |  Önceki uçuşlardan T50 ve T48",
        "A = 18 kanal • B = 20 kanal • Altı motor eşit ağırlıklı • SS örnek standart sapması • Azalma, A ortalamasına göre hesaplanır.",
        ["Ölçüt","Birim","A ort.","B ort.","A SS","B SS","Azalma","B daha düşük / 6"],
        [22,16,15,15,15,15,17,22],rows,{3:num,4:num,5:num,6:num,7:pct})
    plots = book.create_sheet("Grafikler")
    plots.sheet_view.showGridLines = False
    plots.sheet_view.zoomScale = 75
    for i,(k,label,unit) in enumerate(zip(metrics, labels, units)):
        t = compare(df,k)
        ws = add_table(book,label,f"Motor bazında {label}  •  {unit}",
            "Azalma = (A − B) / A. Negatif değer artış gösterir. Süre ve epoch düşüşü tek başına daha iyi tahmin anlamına gelmez.",
            ["Motor","A • 18 kanal","B • 20 kanal","Fark (A − B)","Azalma"],
            [17,23,23,23,20],list(t.itertuples(name=None)),{2:num,3:num,4:num,5:pct})
        add_chart(plots,ws,("A1","N1","A22","N22")[i],label,unit,(2,3),("A • Temel","B • Geçmiş"),5,10)
    rows, history = [], []
    for r in df.itertuples():
        rows.append([r.fold,r.motor,r.variant,r.channels,r.mae,r.rmse,r.training_seconds,
                     r.best_epoch,len(r.history["loss"]),r.train_windows,r.val_windows])
        for i,v in enumerate(r.history["val_loss"]):
            history.append([r.motor,r.variant,i+1,r.history["loss"][i],v,
                            r.history["val_mae"][i]*r.target_std])
    add_table(book,"Koşular","12 eğitim  |  Seed 42",
        "Süre yalnızca model.fit çağrısını içerir. MAE ve RMSE, en düşük doğrulama kaybındaki ağırlıklarla hesaplanmıştır.",
        ["Fold","Motor","Model","Kanal","MAE","RMSE","Süre (sn)","En iyi epoch","Epoch sayısı","Eğitim penceresi","Doğrulama penceresi"],
        [12]*6+[15,16,16,20,24],rows,{5:num,6:num,7:num})
    add_table(book,"Eğitim geçmişi","Epoch bazında öğrenme",
        "MSE standart RUL ölçeğindedir. MAE orijinal çevrim birimine dönüştürülmüştür.",
        ["Motor","Model","Epoch","Eğitim MSE","Doğrulama MSE","Doğrulama MAE"],
        [15,15,15,20,21,22],history,dict.fromkeys((4,5,6),"0.000000"))
    add_table(book,"Motor ayrımları","Eğitim grupları ve geçmiş kanal ölçekleri",
        "Her iki koşulda aynı pencereler. Ek kanal ortalama ve SS değerleri yalnızca geçmişi olan eğitim pencerelerinden öğrenilir.",
        ["Fold","Eğitim","Doğrulama","RUL ort.","RUL SS","T50 ort.","T48 ort.","T50 SS","T48 SS"],
        [12,26,17]+[15]*6,[[r.fold,", ".join(map(str,sorted(set(ENGINES)-{r.motor}))),r.motor,
        r.target_mean,r.target_std,*r.history_mean,*r.history_std] for r in df[df.variant=="B"].itertuples()],
        dict.fromkeys(range(4,10),num))
    add_table(book,"Uçuşlar","Uçuş ortalamaları ve gecikmeli özellikler",
        "Uçuş ortalamaları yalnızca sonraki uçuşlarda kullanılır. Geçmişi olmayan satırlar ölçeklemeden önce boş bırakılmıştır.",
        ["Motor","Uçuş","Uçuş T50","Uçuş T48","Geçmiş sayısı","Geçmiş T50","Geçmiş T48"],
        [15,15,18,18,18,19,19],list(f.astype(object).where(f.notna(),None).itertuples(index=False,name=None)),
        dict.fromkeys((3,4,6,7),num))
    add_table(book,"Yöntem","Protokol ve bilgi sızıntısı kontrolleri",
        "DS02 geliştirme motorları • 5 eğitim + 1 doğrulama • Resmî test kullanılmadı.",
        ["Konu","Açıklama"],[30,104],[
        ("A ve B","256 zaman adımı, kayma 1024. A 18 kanal içerir. B iki geçmiş ortalamasını 256 adım boyunca sabit olarak ekler."),
        ("Zamansal sıra","Motor içinde kronolojik sıralama, bir uçuş gecikme ve en çok beş tamamlanmış uçuş. Her uçuş ortalaması tüm örneklerden hesaplanır ve eşit ağırlık alır."),
        ("Başlangıç","İlk uçuş için iki kanal standart ölçekte 0. Sonraki dört uçuşta yalnızca mevcut 1–4 geçmiş uçuş kullanılır."),
        ("Doğrulama",f"{flights} uçuşta doğrudan dilim kontrolü. {tests} değişiklik testinde mevcut ve gelecek ölçümler değiştirildi. Geçmiş ve diğer motorlar sabit kaldı."),
        ("Eğitim","LSTM 32 • Dropout 0,2 • Dense 32 ReLU • Adam 0,001 • Batch 64 • Standart RUL • MSE • En fazla 50 epoch"),
        ("Erken durdurma","val_loss • Sabır 5 • En iyi ağırlıklara dönüş. Aynı doğrulama motorunun epoch seçiminde kullanılması sonuçları iyimser gösterebilir."),
        ("Sınırlar","Tek seed. Önceki sensör keşfi altı geliştirme motorunu kapsıyor. Bu sonuçlar bağımsız test kanıtı sağlamaz.")])
    path = ROOT/"reports"/"t50_t48_temporal"/f"t50_t48_temporal_{dest.name}.xlsx"
    return save_report(book,path)


if __name__ == "__main__":
    print(write_report(run_experiment()))


