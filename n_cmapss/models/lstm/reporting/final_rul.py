"""Reconstruct development-fold RUL curves from saved predictions only."""
from io import BytesIO
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.drawing.image import Image
from .excel_report import add_table, save_report

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "processed/experiments"
RUN = EXP / "stride_final/seed42_b54qx7fm"
MOTORS = (2, 5, 10, 16, 18, 20)
PHASES = ("İlk", "Orta", "Son")
NAVY, TEAL, RUST = "#183953", "#008578", "#C1562D"


def load_windows():
    pred = pd.read_csv(EXP/"rul_range_predictions.csv")
    meta = pd.read_csv(ROOT/"processed/window_metadata.csv")
    w = meta.merge(pred, on="window_id", validate="one_to_one").sort_values("start_row")
    assert len(w) == len(pred) == len(meta) == 5270
    assert set(w.unit) == set(MOTORS) and (w.validation_motor == w.unit).all()
    assert (w.true_rul == w.rul).all() and (w.end_row-w.start_row == 256).all()
    assert w.groupby(["unit","cycle"]).start_row.diff().dropna().eq(1024).all()
    assert w.groupby(["unit","cycle"]).true_rul.nunique().eq(1).all()
    archive = pd.read_csv(EXP/"vanilla_cross_validation_results.csv")
    ref = archive.query("seed==42 and units==32 and dropout==0.2 and batch_size==64 and epochs==50")
    for fold,m in enumerate(MOTORS,1):
        g = w[w.unit==m]
        r = json.loads((RUN/f"s1024_motor{m}.json").read_text())
        a = ref[ref.validation_motor==m].iloc[0]
        assert (r["motor"],r["stride"],r["validation_stride"],r["seed"]) == (m,1024,1024,42)
        assert (g.fold==fold).all() and (g.best_epoch==r["best_epoch"]).all()
        assert r["best_epoch"] == a.best_epoch and len(g)==r["val_windows"]
        assert g.train_max_rul.eq(w.loc[w.unit!=m,"true_rul"].max()).all()
        assert hashlib.sha256(g.start_row.to_numpy("<i8").tobytes()).hexdigest()==r["val_hash"]
        e = g.predicted_rul-g.true_rul
        for target in ([r["mae"],r["rmse"]],[a.val_mae,a.val_rmse]):
            np.testing.assert_allclose([e.abs().mean(),np.sqrt((e**2).mean())],target,atol=1e-6)
    np.testing.assert_allclose(w.predicted_rul-w.true_rul,w.error,atol=5e-6)
    return w[["unit","cycle","window_id","true_rul","predicted_rul","train_max_rul"]].copy()


def errors(t):
    t = t.copy()
    t["error"] = t.predicted_rul-t.true_rul
    t["absolute"] = t.error.abs()
    t["direction"] = np.select([t.error<0,t.error>0], ["Eksik","Fazla"],default="Eşit")
    return t


def flights_and_windows():
    w = load_windows()
    f = w.groupby(["unit","cycle"],as_index=False).agg(
        windows=("window_id","size"),true_rul=("true_rul","first"),
        predicted_rul=("predicted_rul","mean"),train_max_rul=("train_max_rul","first"))
    f["phase"] = ""
    for _,g in f.groupby("unit"):
        for name,idx in zip(PHASES,np.array_split(g.index.to_numpy(),3)):
            f.loc[idx,"phase"] = name
    w = w.merge(f[["unit","cycle","phase"]],on=["unit","cycle"],validate="many_to_one")
    return errors(f),errors(w)


def stats(g):
    e = g.error
    return {"n":len(g),"MAE":e.abs().mean(),"RMSE":np.sqrt((e**2).mean()),
            "Sapma":e.mean(),"Eksik":(e<0).mean(),"Fazla":(e>0).mean(),"Eşit":(e==0).mean()}


def summary(t, phases=False):
    rows = []
    for m,g in t.groupby("unit"):
        for name in (PHASES if phases else ["Tümü"]):
            x = g[g.phase==name] if phases else g
            rows.append({"Motor":m,"Dönem":name,"Uçuşlar":f"{x.cycle.min()}–{x.cycle.max()}",**stats(x)})
    return pd.DataFrame(rows)


def diagnose(f,w):
    rows = []
    for level,t in [("Uçuş",f),("Pencere",w)]:
        m = t[t.unit==5]
        assert ((m.true_rul>m.train_max_rul)==(m.cycle<=7)).all()
        for lo,hi in [(1,7),(8,30),(31,60),(61,89),(8,89)]:
            g = m[m.cycle.between(lo,hi)]
            rows.append({"Düzey":level,"Uçuşlar":f"{lo}–{hi}",**stats(g),
                         "Kare hata payı":(g.error**2).sum()/(m.error**2).sum()})
    return pd.DataFrame(rows)


def motor_plot(f,motor):
    import matplotlib.pyplot as plt
    g = f[f.unit==motor]
    fig,(top,low) = plt.subplots(2,1,figsize=(11,5.6),sharex=True,
                                 height_ratios=[2.2,1],layout="constrained")
    for name,bg in zip(PHASES,["#EEF4F8","#FBF7F0","#EEF8F6"]):
        part = g[g.phase==name]
        for a in (top,low):
            a.axvspan(part.cycle.min()-.5,part.cycle.max()+.5,color=bg,zorder=-2)
        top.text(part.cycle.mean(),.96,name,transform=top.get_xaxis_transform(),
                 ha="center",va="top",color="#506575",fontsize=10)
    top.plot(g.cycle,g.true_rul,color=NAVY,lw=2.3,label="Gerçek RUL")
    top.plot(g.cycle,g.predicted_rul,color=TEAL,lw=1.9,marker="o",ms=2.4,label="Uçuş ortalaması")
    top.set(ylabel="RUL (çevrim)",ylim=(-2,1.16*max(g.true_rul.max(),g.predicted_rul.max())))
    top.set_title(f"Motor {motor}   •   {len(g)} uçuş",loc="left",color=NAVY,weight="bold",pad=12)
    top.legend(loc="upper right",bbox_to_anchor=(1,1.17),ncol=2,frameon=False)
    low.bar(g.cycle,g.error,color=np.where(g.error<0,RUST,TEAL),width=.78,label="Tahmin − gerçek")
    low.plot(g.cycle,g.absolute,color=NAVY,lw=1.3,label="Mutlak hata")
    low.axhline(0,color="#44586B",lw=.8)
    low.set(xlabel="Uçuş numarası",ylabel="Hata (çevrim)",xlim=(.4,g.cycle.max()+.6))
    low.set_xticks([1,*range(10,int(g.cycle.max())-2,10),int(g.cycle.max())])
    low.legend(loc="upper center",bbox_to_anchor=(.5,-.35),ncol=2,frameon=False)
    for a in (top,low):
        a.grid(axis="y",alpha=.2)
        a.spines[["right","top"]].set_visible(False)
    return fig


def compare_plot(f,w):
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,2,figsize=(13,7.5),layout="constrained")
    for ax,key in zip(axes[0],["MAE","RMSE"]):
        t = pd.DataFrame({name:summary(d).set_index("Motor")[key]
                          for name,d in [("Pencere",w),("Uçuş",f)]})
        t.plot.bar(ax=ax,rot=0,color=[NAVY,TEAL],width=.77)
        ax.set(title=key,ylabel="Çevrim",ylim=(0,t.max().max()*1.28))
    phase = summary(f,True).pivot(index="Motor",columns="Dönem",values="MAE")
    phase[list(PHASES)].plot.bar(ax=axes[1,0],rot=0,color=[RUST,NAVY,TEAL],width=.82)
    axes[1,0].set(title="Uçuş MAE • ömür dönemi",ylabel="Çevrim")
    (100*summary(f).set_index("Motor")[["Eksik","Fazla","Eşit"]]).plot.bar(
        ax=axes[1,1],stacked=True,rot=0,color=[RUST,TEAL,"#CCD6DB"])
    axes[1,1].set(title="Uçuş tahminlerinin yönü",ylabel="Uçuş oranı (%)",ylim=(0,122))
    for a in axes.flat:
        a.set_axisbelow(True)
        a.grid(axis="y",alpha=.2)
        a.legend(frameon=False,ncol=3,fontsize=9,loc="upper right")
        a.spines[["right","top"]].set_visible(False)
    return fig


def export(dest):
    import matplotlib.pyplot as plt
    f,w = flights_and_windows()
    book = Workbook()
    book.remove(book.active)
    num,pct = "0.000","0.00%"
    def table(name,title,note,t):
        formats = {j:(pct if key in ("Eksik","Fazla","Eşit","Kare hata payı") else num)
                   for j,key in enumerate(t.columns,1) if t[key].dtype.kind=="f"}
        return add_table(book,name,title,note,list(t.columns),
                         [max(14,len(k)+6) for k in t.columns],list(t.itertuples(index=False,name=None)),formats)
    def plot(ws,fig,anchor):
        buf = BytesIO()
        fig.savefig(buf,format="png",dpi=140,bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        image = Image(buf)
        image.height *= 970/image.width
        image.width = 970
        ws.add_image(image,anchor)
    overview = pd.DataFrame([{"Düzey":name,"Kayıt":len(t),**summary(t)[
        ["MAE","RMSE","Sapma","Eksik","Fazla","Eşit"]].mean().to_dict()} for name,t in
        [("Pencere",w),("Uçuş",f)]])
    ws = table("Özet","Final Vanilla LSTM   |   RUL tahminleri",
        "DS02 • 256 × 18 • stride 1024 • seed 42 • Altı motor eşit ağırlıklı. Hata = tahmin − gerçek, birim çevrim.",overview)
    plot(ws,compare_plot(f,w),"A8")
    for m in MOTORS:
        t = f[f.unit==m]
        ws = table(f"Motor {m}",f"Motor {m}   |   Gerçek ve tahmini RUL",
            "Uçuş içindeki pencere tahminlerinin ortalaması. Negatif sapma eksik, pozitif sapma fazla tahmindir.",
            pd.concat([summary(t),summary(t,True)]))
        plot(ws,motor_plot(f,m),"A10")
    for label,t in [("Uçuş",f),("Pencere",w)]:
        for phase in (False,True):
            name = label + (" dönemleri" if phase else " metrikleri")
            table(name,name,"n bu düzeydeki gözlem sayısıdır. Dönemler motorun kronolojik uçuş sayısına göre belirlenir.",summary(t,phase))
    table("Motor 5 tanı","Motor 5   |   İlk yedi uçuşun etkisi",
          "Kare hata payı, ilgili düzeyin toplamına göredir. 8–89 satırı karşılaştırma için eklenmiştir ve önceki üç aralığı kapsar.",diagnose(f,w))
    for name,t in [("Uçuş ayrıntısı",f),("Pencere ayrıntısı",w)]:
        data = t.rename(columns=dict(unit="Motor",cycle="Uçuş",window_id="Pencere ID",windows="Pencere sayısı",
            true_rul="Gerçek RUL",predicted_rul="Tahmini RUL",train_max_rul="Eğitim üst sınırı",
            phase="Dönem",error="İşaretli hata",absolute="Mutlak hata",direction="Yön"))
        ws = table(name,name,"Hata = tahmini RUL − gerçek RUL. İşaretli ve mutlak hatalar yuvarlama öncesinde hesaplandı.",data)
        ws.sheet_view.zoomScale = 80
    add_table(book,"Kaynak ve yorum","Veri kaynağı ve yorum sınırları",
        "Geliştirme kümesi • Motor bazlı 5+1 doğrulama • Bağımsız test yapılmadı.",
        ["Konu","Yorum"],[27,104],[
        ("Kaynak","processed/experiments/rul_range_predictions.csv ile processed/window_metadata.csv, pencere kimliğinden bire bir birleştirildi."),
        ("Doğrulama","Pencere sırası, motor, en iyi epoch, MAE ve RMSE, stride_final/seed42_b54qx7fm içindeki 1024 kayıtlarıyla doğrulandı."),
        ("Dönemler","Uçuşlar sırayla üç gruba bölündü. Artan uçuşlar ilk gruplara dağıtıldı. Bu ayrım yalnızca geriye dönük analizde kullanılır."),
        ("Ağırlıklar","Pencere düzeyinde her pencere, uçuş düzeyinde her uçuş eşit ağırlıklı. Özet motor metriklerinin aritmetik ortalamasıdır."),
        ("Motor 5","İlk yedi uçuşun gerçek RUL değeri 82–88, eğitim üst sınırı 81. Bu uçuşlar toplam uçuş kare hatasının %51,40’ını oluşturdu."),
        ("Kalan sapma","8–30. uçuşlar eğitim aralığındayken de tüm uçuş ortalamaları düşük kaldı. Eğitim aralığı tek başına hatayı açıklamıyor."),
        ("Sınır","Aynı motor erken durdurma ve değerlendirmede kullanıldı. Tahmin kayıtları tek başına fiziksel neden göstermez.")])
    return save_report(book,dest)


