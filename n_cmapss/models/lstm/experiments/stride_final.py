"""Fixed validation stride analysis. Importing this file never starts training."""
from pathlib import Path
import json
import sys
import hashlib
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.lstm.training.splitting import ENGINES
from models.lstm.training.scaling import scale_targets, inverse_rul

EXP = ROOT / "processed/experiments"
BASE = EXP / "stride_final"
OLD = EXP / "t50_t48_temporal/seed42_6p39nkxh"
DIAG = ROOT / "reports/historical/Motor_5_ve_Sensor_Analizleri.xlsx"
STRIDES = (256, 512, 1024)
PLAN = [(512,m) for m in ENGINES] + [(256,m) for m in ENGINES if m != 5]


def layout(flights, windows):
    # Enumerate all complete 256-sample windows from each flight's start.
    rows = [(f.unit,f.cycle,i,i-f.start_row,f.rul) for f in flights
            for i in range(f.start_row,f.end_row-255,256)]
    w = pd.DataFrame(rows, columns=["unit","cycle","start","offset","rul"])
    reference = w[w.offset % 1024 == 0]
    assert list(reference[["unit","cycle","start","rul"]].itertuples(index=False,name=None)) == [
        (a.unit,a.cycle,a.start_row,a.rul) for a in windows]
    assert all(a.end_row-a.start_row==256 for a in windows)
    assert set(w.unit)==set(ENGINES)
    return w


def masks(w, stride, motor):
    assert stride in STRIDES and motor in ENGINES
    tr = ((w.unit!=motor) & (w.offset % stride == 0)).to_numpy()
    va = ((w.unit==motor) & (w.offset % 1024 == 0)).to_numpy()
    assert set(w.unit[tr])==set(ENGINES)-{motor}
    assert not (tr & va).any()
    return tr,va


def audit(w, flights, windows):
    from preprocessing.data_loader import split_windows_by_fold
    archive = pd.read_csv(EXP/"vanilla_cross_validation_results.csv").query("units==32").set_index("validation_motor")
    prior = pd.read_csv(EXP/"vanilla_stride256_seed42.csv").set_index("validation_motor")
    fixed = pd.read_excel(DIAG,0).query("Bölüm == 'Tüm uçuşlar'").set_index("Eğitim stride")
    saved = {}
    specs = {}
    for fold,motor in enumerate(ENGINES,1):
        pool,hold = split_windows_by_fold(windows,fold)
        assert {a.unit for a in pool}==set(ENGINES)-{motor}
        total = sum(f.row_count for f in flights if f.unit!=motor)
        starts = np.array([a.start_row for a in hold],dtype="<i8")
        for stride in STRIDES:
            tr,va = masks(w,stride,motor)
            np.testing.assert_array_equal(w.start[va],starts)
            y = w.rul[tr].to_numpy("float32")
            k = (stride,motor)
            specs[k] = dict(fold=fold,motor=motor,stride=stride,validation_stride=1024,
                train_windows=int(tr.sum()),val_windows=int(va.sum()),raw_samples=total,
                coverage=float(tr.sum()*256/total),val_hash=hashlib.sha256(starts.tobytes()).hexdigest(),
                target_mean=float(y.mean()),target_std=float(y.std()))
            if stride==1024:
                a = json.loads((OLD/f"fold{fold}_A.json").read_text())
                r = archive.loc[motor]
                assert a["motor"]==motor and a["seed"]==r.seed==42 and a["channels"]==18
                assert r.batch_size==64 and r.dropout==0.2 and r.epochs==50
                assert a["train_windows"]==len(pool)==len(y) and a["val_windows"]==len(hold)
                np.testing.assert_allclose([a["mae"],a["rmse"],a["target_mean"],a["target_std"]],
                                           [r.val_mae,r.val_rmse,y.mean(),y.std()])
                saved[k] = {j:a[j] for j in ("mae","rmse","best_epoch","training_seconds")}
                saved[k]["source"] = "Arşiv A"
            if stride==256:
                r = prior.loc[motor]
                assert r.train_windows==len(y) and r.validation_windows==sum(w.unit==motor)
                assert r.validation_windows!=len(hold)
                np.testing.assert_allclose([r.train_rul_mean,r.train_rul_std],[y.mean(),y.std()])
                if motor==5:
                    f = fixed.loc[256]
                    assert f["Eğitim penceresi"]==len(y) and f["Doğrulama penceresi"]==len(hold)
                    saved[k] = dict(mae=float(f.MAE),rmse=float(f.RMSE),best_epoch=int(f["En iyi epoch"]),
                                    training_seconds=None,source="Motor 5 arşivi")
    assert set(specs)-set(saved)==set(PLAN)
    return specs,saved


def train_one(x,y,w,stride,motor):
    from sklearn.preprocessing import StandardScaler
    import tensorflow as tf
    from models.lstm.training.reproducibility import reset_seed
    from models.lstm.architectures.lstm_architectures import build_vanilla_lstm
    if (stride,motor) not in PLAN:
        raise ValueError("Training prohibited for this pair")
    train,val = masks(w,stride,motor)
    xt,xv = x[train],x[val]
    scaler = StandardScaler()
    xt = scaler.fit_transform(xt.reshape(-1,18)).reshape(xt.shape).astype("float32")
    xv = scaler.transform(xv.reshape(-1,18)).reshape(xv.shape).astype("float32")
    assert scaler.n_samples_seen_==len(xt)*256
    yt,yv,mu,sd = scale_targets(y[train],y[val])
    reset_seed(42)
    model = build_vanilla_lstm(units=32,dropout=0.2,window_size=256,n_features=18)
    model.compile(optimizer="adam",loss="mse",metrics=["mae"])
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=5,restore_best_weights=True)
    start = perf_counter()
    h = model.fit(xt,yt,validation_data=(xv,yv),batch_size=64,epochs=50,
                  shuffle=True,callbacks=[stop],verbose=0).history
    elapsed = perf_counter()-start
    pred = inverse_rul(model.predict(xv,verbose=0).ravel(),mu,sd)
    err = pred-y[val]
    rmse = float(np.sqrt(np.mean(err**2)))
    np.testing.assert_allclose(rmse,np.sqrt(min(h["val_loss"]))*sd,rtol=1e-5)
    return dict(mae=float(np.abs(err).mean()),rmse=rmse,training_seconds=elapsed,
                best_epoch=int(np.argmin(h["val_loss"]))+1,source="Yeni",history=h)


def run():
    from preprocessing.discover_flights import discover_flights
    from preprocessing.data_loader import load_window_metadata
    from models.lstm.experiments import stride256_experiment as previous
    from models.lstm.training.reproducibility import enable_determinism
    if not __debug__:
        raise RuntimeError("Assertions required")
    flights,windows = discover_flights(),load_window_metadata()
    w = layout(flights,windows)
    specs,saved = audit(w,flights,windows)
    assert previous.STRIDE==previous.WINDOW_SIZE==256
    enable_determinism()
    x,y,units = previous.discover_windows()
    assert x.shape==(len(w),256,18)
    np.testing.assert_array_equal(units,w.unit)
    np.testing.assert_array_equal(y,w.rul)
    BASE.mkdir(exist_ok=True)
    dest = Path(mkdtemp(prefix="seed42_",dir=BASE))
    print("AUDIT",dest,len(w),len(windows),flush=True)
    for k in [*saved,*PLAN]:
        r = saved[k] if k in saved else train_one(x,y,w,*k)
        with (dest/f"s{k[0]}_motor{k[1]}.json").open("x") as out:
            json.dump(dict(**specs[k],**r,seed=42),out,indent=2,allow_nan=False)
        print("RESULT",k,r["mae"],r["rmse"],r["training_seconds"],flush=True)
    return dest


def read_results(dest):
    rows = []
    for s in STRIDES:
        for motor in ENGINES:
            r = json.loads((Path(dest)/f"s{s}_motor{motor}.json").read_text())
            assert (r["stride"],r["motor"],r["validation_stride"],r["seed"])==(s,motor,1024,42)
            if (s,motor) in PLAN:
                assert r["source"]=="Yeni"
                assert np.argmin(r["history"]["val_loss"])+1==r["best_epoch"]
            else:
                assert "history" not in r
            assert np.isclose(r["coverage"],r["train_windows"]*256/r["raw_samples"])
            rows.append(r)
    df = pd.DataFrame(rows)
    assert df.groupby("motor")[["val_hash","val_windows","raw_samples"]].nunique().eq(1).all().all()
    assert df.training_seconds.isna().sum()==1
    return df


def summary(df):
    out = df.groupby("stride").agg(
        MAE=("mae","mean"),RMSE=("rmse","mean"),MAE_SS=("mae","std"),RMSE_SS=("rmse","std"),
        train=("train_windows","mean"),coverage=("coverage","mean"),
        seconds=("training_seconds","mean"),timed=("training_seconds","count"))
    matched = df[df.motor!=5].groupby("stride").training_seconds.mean()
    out["matched"] = matched
    for key in ["MAE","RMSE"]:
        out[key+"_gain"] = 1-out[key]/out.loc[1024,key]
    return out


def by_motor(df,metric):
    return df.pivot(index="motor",columns="stride",values=metric).reindex(columns=STRIDES)


def comparison_plots(df, metrics, titles, units):
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(13,4),layout="constrained")
    for ax,key,title,unit in zip(axes,metrics,titles,units):
        t = by_motor(df,key)
        if key=="coverage":
            t = 100*t
        t.plot.bar(ax=ax,rot=0,width=.8,color=["#1C4764","#078276","#C06027"])
        ax.set(title=title,ylabel=unit,xlabel="Doğrulama motoru",ylim=(0,1.25*t.max().max()))
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
        ax.legend(ncol=3,frameon=False,loc="upper right")
        if key=="training_seconds":
            ax.text(.74,1,"—",ha="center")
    return fig


def write_report(dest):
    from openpyxl import Workbook
    from openpyxl.chart import BarChart, Reference
    from models.lstm.reporting.excel_report import add_table,save_report
    df = read_results(dest)
    agg = summary(df)
    book = Workbook()
    book.remove(book.active)
    num,pct = "0.000",'0.00%;[Red]-0.00%;0.00%'
    sheet = add_table(book,"Özet","Vanilla LSTM   |   Eğitim pencerelerinin kayması",
        "Pencere 256 • Doğrulama stride 1024 • 6 motor eşit ağırlıklı • SS örnek standart sapması • Pozitif azalma daha düşük hatadır.",
        ["Stride","MAE","RMSE","MAE SS","RMSE SS","Eğitim penceresi¹","Kullanım¹","Süre¹ (sn)","Süre n","Ortak süre² (sn)","MAE azalma","RMSE azalma"],
        [13,14,14,14,14,19,15,15,12,20,17,17],
        list(agg.itertuples(name=None)),{2:num,3:num,4:num,5:num,6:"0.0",7:pct,8:"0.00",10:"0.00",11:pct,12:pct})
    sheet.sheet_view.zoomScale = 80
    for i,line in enumerate([
        "¹ Fold ortalaması. Süre yalnız kayıtlı eğitimleri kapsar. Motor 5 için stride 256 süresi bulunmuyor.",
        "² Ortak ortalama üç koşulda da Motor 5 dışındaki beş motoru kapsar. Süreler farklı çalıştırmalarda ölçülmüştür.",
        "MAE ve RMSE birimi RUL çevrimidir. Azalma = 1 − ortalama hata / stride 1024 ortalama hatası.",
        "Stride 256 Motor 5 sonucu arşivde iki ondalıkla kayıtlıdır. 1024 sonuçları altı arşiv kaydından alınmıştır."],10):
        sheet.merge_cells(start_row=i,end_row=i,start_column=1,end_column=12)
        sheet.cell(i,1,line)
        sheet.row_dimensions[i].height=24
    plots = book.create_sheet("Grafikler")
    plots.sheet_view.showGridLines=False
    plots.sheet_view.zoomScale=70
    for i,(key,title,unit) in enumerate([
            ("mae","MAE","Çevrim"),("rmse","RMSE","Çevrim"),
            ("train_windows","Eğitim pencereleri","Pencere"),("coverage","Veri kullanımı","Oran"),
            ("training_seconds","Eğitim süresi","Saniye"),("best_epoch","En iyi epoch","Epoch")]):
        t = by_motor(df,key)
        note = "Her sütun eğitim stride değerini gösterir. Doğrulama başlangıçları ve pencere sırası sabittir."
        if key=="training_seconds":
            note = "Motor 5 için 256 süresi bilinmiyor. Boş değer sıfır değildir. Yalnız model.fit süresi kaydedilmiştir."
        if key=="coverage":
            note = "Eğitim penceresi sayısı × 256 / beş eğitim motorundaki tüm zaman adımları. Pencereler örtüşmez."
        fmt = pct if key=="coverage" else ("0" if i in (2,5) else num)
        ws = add_table(book,title,f"{title}   |   {unit}",note,["Motor","Stride 256","Stride 512","Stride 1024"],
                       [20,28,28,28],list(t.astype(object).where(t.notna(),None).itertuples(name=None)),
                       {2:fmt,3:fmt,4:fmt})
        chart = BarChart()
        chart.type,chart.grouping = "col","clustered"
        chart.title = title if key!="training_seconds" else "Eğitim süresi • Motor 5 / 256 eksik"
        chart.width,chart.height=19,10
        chart.y_axis.title,chart.x_axis.title=unit,"Doğrulama motoru"
        chart.y_axis.scaling.min=0
        if key=="coverage":
            chart.y_axis.numFmt="0%"
        chart.legend.position="b"
        chart.visible_cells_only=False
        chart.add_data(Reference(ws,min_col=2,max_col=4,min_row=4,max_row=10),titles_from_data=True)
        chart.set_categories(Reference(ws,min_col=1,min_row=5,max_row=10))
        for series,color in zip(chart.series,("1C4764","078276","C06027")):
            series.graphicalProperties.solidFill=color
        plots.add_chart(chart,("A" if i%2==0 else "O")+str(1+22*(i//2)))
    rows = [[r.motor,r.stride,r.train_windows,r.val_windows,r.raw_samples,r.coverage,
             r.mae,r.rmse,r.best_epoch,None if pd.isna(r.training_seconds) else r.training_seconds,
             r.source,r.target_mean,r.target_std] for r in df.itertuples()]
    detail = add_table(book,"Koşular","18 motor ve stride eşleşmesi",
        "11 yeni eğitim • 6 arşiv A kaydı • 1 Motor 5 kaydı • RUL katsayıları eğitim pencerelerinden hesaplandı.",
        ["Motor","Stride","Eğitim","Doğrulama","Ham örnek","Kullanım","MAE","RMSE","Epoch","Süre (sn)","Kaynak","RUL ort.","RUL SS"],
        [12,12,14,16,16,15,13,13,12,15,22,15,15],rows,{6:pct,7:num,8:num,10:"0.00",12:num,13:num})
    detail.sheet_view.zoomScale=75
    add_table(book,"Doğrulama","Arşiv pencerelerinin kimlik kontrolü",
        "SHA-256, her motorun stride 1024 başlangıç satırı dizisinden hesaplanır. Arşiv koşularında kaynak koddan yeniden kurulan dizidir.",
        ["Motor","Pencere","Başlangıç satırları • SHA-256"],[16,16,82],
        [[r.motor,r.val_windows,r.val_hash] for r in df[df.stride==1024].itertuples()])
    old = pd.read_csv(EXP/"vanilla_stride256_seed42.csv").set_index("validation_motor")
    prev512 = pd.read_excel(DIAG,"LSTM Sensör Düzeltmesi").query("Sensör=='Ham' and Bölüm=='Tümü'").set_index("Motor")
    table = df[df.stride==512]
    add_table(book,"Arşiv denetimi","Önceki kayıtların uyumluluğu",
        "Eski 256/256 doğrulaması dışlandı. Önceki ham 512/1024 ölçümleri yalnız kontrol içindir. Özette 512 için yeni ölçümler kullanılır.",
        ["Motor","Eski 256 doğrulama","Sabit doğrulama","Arşiv 512 MAE","Yeni 512 MAE","Arşiv 512 RMSE","Yeni 512 RMSE"],
        [12,21,20,18,18,18,18],[[r.motor,old.at[r.motor,"validation_windows"],r.val_windows,
        prev512.at[r.motor,"MAE"],r.mae,prev512.at[r.motor,"RMSE"],r.rmse] for r in table.itertuples()],
        dict.fromkeys(range(4,8),num))
    add_table(book,"Yöntem","Protokol ve yorumlama", "N-CMAPSS DS02 • Geliştirme motorları • Seed 42",
        ["Konu","Açıklama"],[28,105],[
        ("Model","Girdi 256 × 18 • LSTM 32 • Dropout 0,2 • Dense 32 ReLU • Adam 0,001 • Batch 64 • MSE • En fazla 50 epoch"),
        ("Protokol","5 eğitim + 1 doğrulama. val_loss, sabır 5 ve en iyi ağırlıklara dönüş. Doğrulama motoru seçimde kullanıldığından bağımsız test skoru yoktur."),
        ("Ölçekleme","StandardScaler ve hedef RUL ortalaması ile SS yalnız eğitim motorlarından öğrenildi. Tahminler çevrim birimine dönüştürüldü."),
        ("Pencere","Başlangıçlar her uçuşta sıfırlanır. Tamamlanmamış son parça dışarıda bırakılır. Kullanım oranı boşlukları ve uçuş sonlarını hesaba katar."),
        ("1024",str(OLD.relative_to(ROOT))+" • fold*_A.json • vanilla_cross_validation_results.csv ile doğrulandı. Yeniden eğitilmedi."),
        ("256 / Motor 5","Motor_5_Hata_Analizi.ipynb • Sabit Pencerede Stride • Tüm uçuşlar. 7,61 ve 10,34 saklanan hassasiyettir. Süre yok."),
        ("Yeni kayıtlar",str(Path(dest).relative_to(ROOT))+" • 512 için altı, 256 için beş eğitim."),
        ("Sınırlılık","Küçük stride her epoch içindeki güncelleme sayısını artırır. Seed tek, süreler donanım yüküne duyarlı. Model seçiminde test verisi yoktur.")])
    return save_report(book,ROOT/"reports"/"stride_final"/f"stride_final_{Path(dest).name}.xlsx")


if __name__=="__main__":
    print(write_report(run()))


