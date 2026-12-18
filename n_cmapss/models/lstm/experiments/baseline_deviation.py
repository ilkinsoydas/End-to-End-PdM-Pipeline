"""First completed flight deviations. Reuse the verified A runs, train only B."""
import json
from pathlib import Path
import sys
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
from preprocessing.data_loader import load_window_metadata, split_windows_by_fold, load_feature_names
from models.lstm.training.splitting import ENGINES
from models.lstm.training.scaling import scale_targets, inverse_rul
from models.lstm.experiments.t50_t48_temporal import compare

EXPERIMENTS = ROOT / "processed/experiments"
SOURCE = EXPERIMENTS / "t50_t48_temporal/seed42_6p39nkxh"
BASE = EXPERIMENTS / "baseline_deviation"
SENSORS = ["T50", "T48"]


def first_references():
    """Read complete first flights, including samples skipped by windowing."""
    rows = []
    with h5py.File(DATA_PATH, "r") as h:
        names = [v.decode().strip() for v in h["X_s_var"][:]]
        ids = h["A_dev"][:, :2].astype(int)
        for unit in ENGINES:
            start = np.flatnonzero(ids[:, 0] == unit)[0]
            cycle = ids[start, 1]
            end = start
            while end < len(ids) and tuple(ids[end]) == (unit, cycle):
                end += 1
            values = h["X_s_dev"][start:end]
            rows.append([unit, cycle, *[values[:, names.index(s)].mean(dtype=np.float64)
                                         for s in SENSORS]])
    return pd.DataFrame(rows, columns=["unit", "cycle", *SENSORS]).set_index("unit")


def deviations(values, units, cycles, refs):
    """Only current samples and the same engine's completed first flight."""
    out = np.full(values.shape, np.nan, dtype=np.float64)
    for unit in np.unique(units):
        idx = np.flatnonzero(units == unit)
        first = refs.at[unit, "cycle"]
        assert cycles[idx[0]] == first and np.all(np.diff(cycles[idx]) >= 0)
        later = idx[cycles[idx] > first]
        out[later] = values[later] - refs.loc[unit, SENSORS].to_numpy()
    return out


def scale_deviations(raw, train):
    observed = np.isfinite(raw[:, 0, 0])
    assert np.all(np.isfinite(raw) == observed[:, None, None])
    scaler = StandardScaler().fit(raw[train & observed].reshape(-1, 2))
    z = np.zeros_like(raw, dtype=np.float32)
    z[observed] = scaler.transform(raw[observed].reshape(-1, 2)).reshape(-1, raw.shape[1], 2)
    assert np.all(z[~observed] == 0)
    return z, scaler


def check_causality(values, units, cycles, refs):
    original = deviations(values, units, cycles, refs)
    for u in np.unique(units):
        idx = np.flatnonzero(units == u)
        first = cycles[idx[0]]
        assert np.isnan(original[idx[cycles[idx] == first]]).all()
        changed = refs.copy()
        changed.loc[u, SENSORS] += 100
        alt = deviations(values, units, cycles, changed)
        keep = (units != u) | (cycles == first)
        np.testing.assert_array_equal(alt[keep], original[keep])
        np.testing.assert_allclose(alt[~keep] - original[~keep], -100)
        # Change later timesteps in a window and every subsequent window of this engine.
        later = idx[cycles[idx] > first]
        cut = later[0]
        altered = values.copy()
        altered[cut, 128:] += 500
        altered[later[1:]] += 500
        after = deviations(altered, units, cycles, refs)
        keep = (units != u) | (cycles <= first)
        np.testing.assert_array_equal(after[keep], original[keep])
        np.testing.assert_array_equal(after[cut, :128], original[cut, :128])
        np.testing.assert_allclose(after[cut, 128:] - original[cut, 128:], 500, atol=.001)
        future = values.copy()
        future[(units == u) & (cycles > cycles[cut])] += 100
        past = (units != u) | (cycles <= cycles[cut])
        np.testing.assert_array_equal(deviations(future, units, cycles, refs)[past], original[past])
    return original


def fit_b(inputs, y, train):
    import tensorflow as tf
    from models.lstm.architectures.lstm_architectures import build_vanilla_lstm
    from models.lstm.training.reproducibility import reset_seed
    xt, xv = inputs[train], inputs[~train]
    yt, yv, mu, sd = scale_targets(y[train], y[~train])
    reset_seed(42)
    model = build_vanilla_lstm(units=32, dropout=0.2, n_features=20)
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                            restore_best_weights=True)
    start = perf_counter()
    h = model.fit(xt, yt, validation_data=(xv, yv), epochs=50, batch_size=64,
                  shuffle=True, callbacks=[stop], verbose=0).history
    seconds = perf_counter() - start
    pred = inverse_rul(model.predict(xv, verbose=0).ravel(), mu, sd)
    err = y[~train] - pred
    rmse = float(np.sqrt(np.mean(err**2)))
    np.testing.assert_allclose(rmse, np.sqrt(min(h["val_loss"]))*sd, rtol=1e-5)
    return dict(variant="B", channels=20, seed=42, history=h, mae=float(np.mean(abs(err))),
                rmse=rmse, training_seconds=seconds, best_epoch=int(np.argmin(h["val_loss"]))+1,
                target_mean=mu, target_std=sd, train_windows=len(xt), val_windows=len(xv))


def baseline(fold):
    return json.loads((SOURCE / f"fold{fold}_A.json").read_text())


def run_experiment():
    from features.dl_sequences import build_sequences
    from models.lstm.training.reproducibility import enable_determinism
    if not __debug__:
        raise RuntimeError("Assertions required")
    assert (WINDOW_SIZE, STRIDE, INPUT_DATASETS) == (256,1024,("W_dev","X_s_dev"))
    windows = load_window_metadata()
    units = np.array([w.unit for w in windows])
    cycles = np.array([w.cycle for w in windows])
    assert set(units) == set(ENGINES)
    last = {}
    for w in windows:
        key = w.unit, w.cycle
        assert w.end_row-w.start_row == 256
        if key in last:
            assert w.start_row-last[key] == 1024
        last[key] = w.start_row
    refs = first_references()
    prior = pd.read_csv(SOURCE/"flights.csv").groupby("unit")[SENSORS].first()
    np.testing.assert_allclose(refs[SENSORS],prior,rtol=1e-10)
    enable_determinism()
    x,y = build_sequences(windows)
    names = [name.strip() for name in load_feature_names()]
    values = x[:,:,[names.index(s) for s in SENSORS]]
    raw = check_causality(values, units, cycles, refs)
    archive = pd.read_csv(EXPERIMENTS/"vanilla_cross_validation_results.csv").query("units==32").set_index("fold")
    for fold, motor in enumerate(ENGINES,1):
        train = units != motor
        tr,va = split_windows_by_fold(windows,fold)
        a = baseline(fold)
        assert {w.unit for w in tr} == set(ENGINES)-{motor} and {w.unit for w in va} == {motor}
        assert (a["motor"],a["seed"],a["channels"],a["train_windows"],a["val_windows"]) == (motor,42,18,len(tr),len(va))
        np.testing.assert_allclose([a["target_mean"],a["target_std"],a["mae"],a["rmse"]],
            [y[train].mean(),y[train].std(),archive.at[fold,"val_mae"],archive.at[fold,"val_rmse"]])
        z,sc = scale_deviations(raw,train)
        other = raw.copy()
        other[~train] += 1000
        z2,sc2 = scale_deviations(other,train)
        np.testing.assert_array_equal(z[train],z2[train])
        np.testing.assert_array_equal(sc.mean_,sc2.mean_)
    BASE.mkdir(exist_ok=True)
    dest = Path(mkdtemp(prefix="seed42_",dir=BASE))
    print("Checks OK",dest,flush=True)
    refs.to_csv(dest/"references.csv")
    np.savez_compressed(dest/"samples.npz",values=values,units=units,cycles=cycles)
    for fold,motor in enumerate(ENGINES,1):
        train = units != motor
        sx = StandardScaler().fit(x[train].reshape(-1,18))
        xs = sx.transform(x.reshape(-1,18)).reshape(x.shape)
        z,sc = scale_deviations(raw,train)
        inputs = np.concatenate((xs,z),axis=2)
        assert inputs.shape == (len(windows),256,20)
        r = fit_b(inputs,y,train)
        r.update(fold=fold,motor=motor,dev_mean=sc.mean_.tolist(),dev_scale=sc.scale_.tolist())
        with (dest/f"fold{fold}_B.json").open("x") as f:
            json.dump(r,f,indent=2,allow_nan=False)
        print("RESULT",motor,r["mae"],r["rmse"],flush=True)
    return dest


def load_results(dest):
    records = []
    for fold,motor in enumerate(ENGINES,1):
        a = baseline(fold)
        b = json.loads((Path(dest)/f"fold{fold}_B.json").read_text())
        for r in (a,b):
            assert (r["fold"],r["motor"],r["seed"]) == (fold,motor,42)
            assert r["best_epoch"] == 1+np.argmin(r["history"]["val_loss"])
        for key in ["train_windows","val_windows","target_mean","target_std"]:
            assert a[key] == b[key]
        records.extend([a,b])
    return pd.DataFrame(records)


def write_report(dest):
    from openpyxl import Workbook
    from models.lstm.reporting.excel_report import add_table,add_chart,save_report
    dest = Path(dest)
    df = load_results(dest)
    refs = pd.read_csv(dest/"references.csv")
    book = Workbook()
    book.remove(book.active)
    num, pct = "0.000", '0.00%;[Red]-0.00%;0.00%'
    metrics = ["mae","rmse","training_seconds","best_epoch"]
    labels = ["MAE","RMSE","Süre","En iyi epoch"]
    units = ["Çevrim","Çevrim","Saniye","Epoch"]
    rows = []
    for k,label,unit in zip(metrics,labels,units):
        t = compare(df,k)
        rows.append([label,unit,t.A.mean(),t.B.mean(),t.A.std(),t.B.std(),
                     1-t.B.mean()/t.A.mean(),int((t.B<t.A).sum())])
    add_table(book,"Özet","İlk uçuş referansı   |   T50 ve T48 sapmaları",
        "Altı motor eşit ağırlıklı • SS örnek standart sapması • A arşivden, B yeni eğitimlerden • Azalma = 1 − B ortalaması / A ortalaması",
        ["Ölçüt","Birim","A ort.","B ort.","A SS","B SS","Azalma","B daha düşük / 6"],
        [20,16,15,15,15,15,17,22],rows,{3:num,4:num,5:num,6:num,7:pct})
    plots = book.create_sheet("Grafikler")
    plots.sheet_view.showGridLines = False
    plots.sheet_view.zoomScale = 75
    for i,(k,label,unit) in enumerate(zip(metrics,labels,units)):
        t = compare(df,k)
        ws = add_table(book,label,f"Motor bazında {label}  •  {unit}",
            "A 18 kanal, B 20 kanal. Azalma = (A − B) / A. Negatif değer artış gösterir. Eğitim süreleri farklı çalıştırmalara aittir.",
            ["Motor","A • Temel","B • Sapma","A − B","Azalma"],[16,23,23,22,20],
            list(t.itertuples(name=None)),{2:num,3:num,4:num,5:pct})
        add_chart(plots,ws,("A1","N1","A22","N22")[i],label,unit,(2,3),("A • Temel","B • Sapma"),5,10)
    add_table(book,"Referanslar","Tamamlanmış ilk uçuş   |   Sıcaklık ortalamaları",
        "İlk uçuşun tüm örnekleri eşit ağırlıklıdır. Referans yalnızca sonraki uçuşlarda kullanılır.",
        ["Motor","İlk uçuş","T50 referansı (°R)","T48 referansı (°R)"],[18,18,30,30],
        list(refs.itertuples(index=False,name=None)),{3:num,4:num})
    add_table(book,"Ölçekleme","Eğitim motorlarından öğrenilen katsayılar",
        "Ek kanalların istatistikleri ilk uçuşları dışlar. Doğrulama motorunun örnekleri hiçbir scaler eğitimine girmez.",
        ["Fold","Eğitim motorları","Doğrulama","RUL ort.","RUL SS","ΔT50 ort.","ΔT48 ort.","ΔT50 SS","ΔT48 SS"],
        [12,25,17]+[15]*6,[[r.fold,", ".join(map(str,sorted(set(ENGINES)-{r.motor}))),r.motor,
        r.target_mean,r.target_std,*r.dev_mean,*r.dev_scale] for r in df[df.variant=="B"].itertuples()],
        dict.fromkeys(range(4,10),num))
    rows,history = [],[]
    for r in df.itertuples():
        rows.append([r.fold,r.motor,r.variant,r.channels,r.mae,r.rmse,r.training_seconds,
                     r.best_epoch,len(r.history["loss"]),r.train_windows,r.val_windows])
        for i,v in enumerate(r.history["val_loss"]):
            history.append([r.motor,r.variant,i+1,r.history["loss"][i],v,
                            r.history["val_mae"][i]*r.target_std])
    add_table(book,"Koşular","Eşleştirilmiş kayıtlar   |   Seed 42",
        "Süre yalnızca model.fit çağrısını içerir. MAE ve RMSE, en düşük doğrulama kaybındaki ağırlıklarla hesaplanmıştır.",
        ["Fold","Motor","Model","Kanal","MAE","RMSE","Süre (sn)","En iyi epoch","Epoch sayısı","Eğitim penceresi","Doğrulama penceresi"],
        [12]*6+[15,16,16,20,24],rows,{5:num,6:num,7:num})
    add_table(book,"Geçmiş","Epoch bazında öğrenme",
        "MSE standart RUL ölçeğindedir. MAE orijinal çevrim birimine dönüştürülmüştür.",
        ["Motor","Model","Epoch","Eğitim MSE","Doğrulama MSE","Doğrulama MAE"],
        [15,15,15,20,21,22],history,dict.fromkeys((4,5,6),"0.000000"))
    add_table(book,"Yöntem","Deney koşulları ve sızıntı kontrolleri",
        "N-CMAPSS DS02 • Altı geliştirme motoru • Bağımsız test kullanılmadı",
        ["Konu","Açıklama"],[28,110],[
        ("A kaynağı",str(SOURCE.relative_to(ROOT))+" • fold1_A.json … fold6_A.json"),
        ("B kaynağı",str(dest.relative_to(ROOT))+" • fold1_B.json … fold6_B.json"),
        ("Özellik","Her adımda güncel T50 ve T48 ölçümünden aynı motorun ilk tamamlanmış uçuş ortalaması çıkarıldı. İlk uçuşta standart ölçekte iki sıfır kullanıldı."),
        ("Zaman kontrolü","Her motorun sonraki uçuşları ve bir pencerenin son 128 adımı değiştirildi. Önceki değerler ve diğer motorlar değişmedi."),
        ("Ölçek kontrolü","Altı fold için doğrulama sapmaları değiştirildi. Eğitim katsayıları ve eğitim kanalları sabit kaldı."),
        ("Model","256 × 18 veya 20 • Kayma 1024 • LSTM 32 • Dropout 0,2 • Dense 32 ReLU • Adam 0,001 • Batch 64 • Standart RUL"),
        ("Seçim","MSE • val_loss • En fazla 50 epoch • Sabır 5 • En iyi ağırlıklara dönüş. Aynı motor hem seçim hem değerlendirmede kullanıldı."),
        ("Sınır","Tek seed. İki kanal birlikte eklendi. Sensörler altı geliştirme motorunda keşfedildi. Bulgular bağımsız test performansını göstermez.")])
    return save_report(book, ROOT/"reports"/"baseline_deviation"/f"baseline_deviation_{dest.name}.xlsx")


if __name__ == "__main__":
    print(write_report(run_experiment()))


