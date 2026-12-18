"""Read-only analysis of saved development results; no data loaders or model imports."""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.chart import BarChart, Reference
from .excel_report import add_table, save_report, load_pairs

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "processed/experiments"
REPORT = ROOT / "reports"
HIST = REPORT / "historical"
MOTORS = [2, 5, 10, 16, 18, 20]
RUNS = {
    "loss_function_ablation": ("loss_function", "seed42_4dh2ml08"),
    "t50_t48_temporal": ("t50_t48_temporal", "seed42_6p39nkxh"),
    "baseline_deviation": ("baseline_deviation", "seed42_pvj4fy9h"),
}
NAMES = ["RUL_Standardization_Analysis", "Loss_Function_Analysis",
         "T50_T48_Temporal_Analysis", "Baseline_Deviation_Analysis"]


def audit_notebooks():
    rows = []
    for name in NAMES:
        path = ROOT/"models/lstm/analysis"/(name+".ipynb")
        cells = [c for c in json.loads(path.read_text())["cells"]
                 if c["cell_type"] == "code" and c["source"]]
        outputs = [o for c in cells for o in c["outputs"]]
        assert all(c["execution_count"] is not None for c in cells)
        assert not any(o["output_type"] == "error" for o in outputs)
        images = sum("image/png" in o.get("data", {}) for o in outputs)
        assert images
        rows.append([name, len(cells), images])
    return pd.DataFrame(rows, columns=["Notebook", "Çalışan hücre", "Grafik"])


def archived():
    data = {}
    for name in ["architecture_cross_validation_results","vanilla_cross_validation_results",
                 "vanilla_batch_dropout_results","vanilla_learning_rate_results",
                 "vanilla_multiseed_results","vanilla_stride256_seed42"]:
        a = pd.read_csv(EXP/(name+".csv"))
        b = pd.read_excel(HIST/(name+".xlsx"))
        pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=1e-6,atol=1e-7)
        assert set(a.validation_motor) == set(MOTORS)
        data[name] = a.rename(columns={"validation_motor":"motor","val_mae":"MAE","val_rmse":"RMSE"})
    return data


def read_sheet(path,sheet,charts):
    w = load_workbook(path, data_only=True)
    assert sum(len(s._charts) for s in w) == charts
    rows = list(w[sheet].values)
    w.close()
    return pd.DataFrame(rows[4:],columns=rows[3])


def scaling_runs():
    root = EXP/"target_scaling_ablation"
    folder = REPORT/"target_scaling"
    src = read_sheet(folder/"target_scaling_seeds_21_42_123_5c04e22402.xlsx","Kayıtlar",8)
    csv = pd.read_csv(root/"target_scaling_summary_seed42.csv").query("row_type == 'engine'")
    original = read_sheet(folder/"target_scaling_ablation_seed42.xlsx","Motor Sonuçları",16)
    assert len(src)==36 and len(csv)==len(original)==6
    rows = []
    for seed in [21,42,123]:
        part = src[src.Seed==seed]
        files = [root/d/f"scale_target_{flag}.json" for d in part["Kaynak klasör"].unique()
                 for flag in (False,True)]
        pairs = load_pairs(files)
        assert len(pairs)==6
        for pair in pairs:
            for flag,label in [(False,"Kapalı"),(True,"Açık")]:
                d = pair[flag]
                m = d["outer_engine"]
                assert d["seed"]==seed and d["SCALE_TARGET"]==flag
                item = part[(part.Motor==m)&(part["Koşul"]==label)]
                assert len(item)==1
                vals = [d["mae"], d["rmse"]]
                np.testing.assert_allclose(vals,item[["MAE","RMSE"]].values[0])
                if seed==42:
                    c = csv[csv.outer_engine==m].iloc[0]
                    assert c.source==item["Kaynak klasör"].iloc[0]
                    np.testing.assert_allclose(vals,[c[k+"_"+str(flag).lower()] for k in ("mae","rmse")])
                    np.testing.assert_allclose(vals,original[original.Motor==m].iloc[0,[2+int(flag),5+int(flag)]].astype(float))
                rows.append([seed,m,d["inner_engine"],label,*vals])
    return pd.DataFrame(rows,columns=["Seed","Motor","İç motor","Durum","MAE","RMSE"])


def paired_runs():
    tables = {}
    control = {}
    for experiment,(folder,run) in RUNS.items():
        dest = EXP/experiment/run
        is_loss = folder=="loss_function"
        path = REPORT/folder/f"{experiment}_{run}.xlsx"
        sheet = read_sheet(path,"Koşular",4)
        records = []
        for f in sorted(dest.glob("fold*.json")):
            r = json.loads(f.read_text())
            if folder=="t50_t48_temporal" and r["variant"]=="A":
                control[r["motor"]] = r
            records.append(r)
        if folder=="baseline_deviation":
            records.extend(control.values())
        assert len(sheet)==len(records)==(18 if is_loss else 12)
        rows = []
        for r in records:
            name = r["loss" if is_loss else "variant"]
            motor = r["motor"]
            assert r["seed"]==42 and MOTORS[r["fold"]-1]==motor
            idx = (sheet.Motor==motor)&(sheet.iloc[:,2]==name)
            assert idx.sum()==1
            v = sheet[idx].iloc[0]
            expected = [r["mae"],r["rmse"],r["best_epoch"],r["training_seconds"]]
            np.testing.assert_allclose(expected,[v.MAE,v.RMSE,v["En iyi epoch"],v["Süre" if is_loss else "Süre (sn)"]])
            h = r["history"]
            assert r["best_epoch"]==1+np.argmin(h["val_mae" if is_loss else "val_loss"])
            rows.append([motor,name,*expected])
        t = pd.DataFrame(rows,columns=["Motor","Model","MAE","RMSE","Epoch","Süre (sn)"])
        assert not t.duplicated(["Motor","Model"]).any()
        tables[folder]=t
    return tables


def diagnostics():
    pressure = pd.read_csv(EXP/"pressure_ratio_ablation_metrics.csv")
    pred = pd.read_csv(EXP/"pressure_ratio_ablation_predictions.csv")
    assert set(pressure.validation_motor)==set(pred.validation_motor)=={2}
    for r in pressure.itertuples():
        e = pred[f"prediction_{r.input_channels}ch"]-pred.true_rul
        np.testing.assert_allclose([abs(e).mean(),np.sqrt((e**2).mean())],[r.mae,r.rmse],rtol=1e-5)
    ranges = pd.read_csv(EXP/"rul_range_summary.csv").query("group == 'all_motors_window_weighted'")
    excel = pd.read_excel(HIST/"rul_range_analysis.xlsx","RUL_Aralik_Ozet")
    np.testing.assert_allclose(ranges[["windows","mae","rmse"]],excel.iloc[:,[1,4,5]],rtol=1e-5)
    pred = pd.read_csv(EXP/"rul_range_predictions.csv")
    assert set(pred.validation_motor)==set(MOTORS)
    for i,r in enumerate(ranges.itertuples()):
        e = pred[(pred.true_rul//20).clip(upper=4)==i].error
        assert len(e)==r.windows
        np.testing.assert_allclose([abs(e).mean(),np.sqrt((e**2).mean())],[r.mae,r.rmse],rtol=1e-5)
    return (pressure[["validation_motor","variant","mae","rmse"]].set_axis(["Motor","Kanal","MAE","RMSE"],axis=1),
            ranges[["rul_range","windows","mae","rmse","mean_error"]].set_axis(["RUL","Pencere","MAE","RMSE","Sapma"],axis=1))


def summarize(t, keys):
    s = t.groupby(keys,sort=False).agg(MAE=("MAE","mean"),RMSE=("RMSE","mean"),
                MAE_SS=("MAE","std"),RMSE_SS=("RMSE","std"),n=("MAE","size"))
    return s.reset_index()


def motor_view(t):
    return pd.concat([t.pivot(index="Motor",columns="Model",values=k).add_prefix(k+" ")
                      for k in ("MAE","RMSE")],axis=1).reset_index()


def collect():
    a = archived()
    s = scaling_runs()
    t = paired_runs()
    press,ranges = diagnostics()
    units = a["vanilla_cross_validation_results"]
    ref = units.query("units == 32").set_index("motor").sort_index()
    history = t["t50_t48_temporal"]
    control = history.query("Model == 'A'").set_index("Motor").sort_index()
    np.testing.assert_allclose(ref[["MAE","RMSE"]],control[["MAE","RMSE"]])
    features = pd.concat([history.replace({"Model":{"A":"Temel","B":"Geçmiş"}}),
        t["baseline_deviation"].query("Model == 'B'").assign(Model="Sapma")])
    scale = s.rename(columns={"Durum":"Model"})
    stride = a["vanilla_stride256_seed42"]
    multi = a["vanilla_multiseed_results"]
    sheets = {
        "Mimari":summarize(a["architecture_cross_validation_results"],["architecture"]),
        "Birim":summarize(units,["units"]),
        "Batch ve dropout":summarize(a["vanilla_batch_dropout_results"],["batch_size","dropout"]),
        "Öğrenme oranı":summarize(a["vanilla_learning_rate_results"],["learning_rate","dropout"]),
        "Arşiv seed":summarize(multi,["seed"]),
        "Stride 256":stride[["motor","validation_windows","MAE","RMSE"]],
        "Ölçekleme":summarize(scale,["Model"]),
        "Seed ve ölçek":summarize(scale,["Seed","Model"]),
        "Ölçek motorları":motor_view(scale.groupby(["Motor","Model"])[["MAE","RMSE"]].mean().reset_index()),
        "Ölçek kayıtları":s,
        "Kayıp":summarize(t["loss_function"],["Model"]),
        "Kayıp motorları":motor_view(t["loss_function"]),
        "Özellik":summarize(features,["Model"]),
        "Özellik motorları":motor_view(features),
        "Basınç":press, "RUL aralıkları":ranges,
    }
    diag = HIST/"Motor_5_ve_Sensor_Analizleri.xlsx"
    for name in ["Sabit Pencerede Stride","Uçuş Ağırlığı","HPT ve LSTM Tahmini","İlk 7 Uçuş Etkisi 256",
                 "İlk 7 Uçuş Etkisi 1024","Ham Ridge Geçmiş Deneyi","LSTM Sensör Genel Özet",
                 "Yüksek RUL Ağırlığı","Ridge Sensör ve Trend"]:
        sheets[name] = pd.read_excel(diag,name)
    sheets["Denetim"] = audit_notebooks()
    sheets.update(supplemental())
    return sheets


def supplemental():
    old = json.loads((ROOT/"models/lstm/archive/LSTM.ipynb").read_text())
    text = "".join("".join(o.get("text",[])) for c in old["cells"] for o in c.get("outputs",[]))
    values = [float(re.findall("Ortalama "+k+r":\s*([0-9.]+)",text)[-1]) for k in ("MAE","RMSE")]
    sensors = []
    for suffix,label in [("","Arşiv"),("_stride256","Stride 256")]:
        f = pd.read_excel(HIST/f"sensor_feature_engineering_analysis{suffix}.xlsx")
        for name in ["T50_mean","T48_mean","T50_mean__rolling_mean_5","T48_mean__rolling_mean_5"]:
            row = f.set_index("feature").loc[name]
            sensors.append([label,name,row.mean_abs_spearman_rul,row.direction_consistency])
    return {"İlk deneme":pd.DataFrame([["LSTM.ipynb",*values]],columns=["Kaynak","MAE","RMSE"]),
            "Sensör keşfi":pd.DataFrame(sensors,columns=["Kayıt","Özellik","Ort. mutlak ρ","Yön tutarlılığı"])}


def check_single_reports():
    files = list((REPORT/"target_scaling").glob("*_fold*_seed*.xlsx"))
    for path in files:
        fold,seed = map(int,re.search(r"fold(\d+)_seed(\d+)_",path.name).groups())
        sheet = read_sheet(path,"Motor Sonuçları",6)
        assert len(sheet)==1
        folders = list((EXP/"target_scaling_ablation").glob(f"fold{fold}_seed{seed}_*"))
        candidates = []
        for d in folders:
            pair, = load_pairs(d.glob("*.json"))
            candidates.append([pair[v][k] for k in ("mae","rmse","best_epoch","training_seconds")
                               for v in (False,True)])
        values = sheet.iloc[0,[2,3,5,6,8,9,11,12]].to_numpy(float)
        assert any(np.allclose(values,x) for x in candidates),path
    return len(files)


NOTES = {
    "Mimari":"5+1 • Seed 42 • val_loss • Her motorun ağırlığı eşit. SS motorlar arasındaki örnek standart sapmasıdır.",
    "Birim":"5+1 • Vanilla LSTM • Seed 42 • Dropout 0,2 • Batch 64 • val_loss",
    "Stride 256":"5+1 • Ayrı pencere kümesi. Her iki kümede de pencere adımı 256. Stride 1024 ile doğrudan sıralanamaz.",
    "Basınç":"Sadece Motor 2 • Ps30/P24 • Stride 256 • 64 birim • 30 sabit epoch. Altı motorluk sonuç yok.",
    "RUL aralıkları":"Pencere ağırlıklı • Sapma = tahmin − gerçek. Negatif sapma kalan ömrün düşük tahmin edildiğini gösterir.",
    "Denetim":"Dört odak notebook’unda boş olmayan kod hücreleri çalıştırılmıştır. Kayıtlı hata bulunmadı.",
    "İlk deneme":"Arşiv notebook çıktısı • 64 birim, ham RUL, 30 epoch. Ayrı tarihsel kayıt. 6,932 değeri doğrulanmadı.",
    "Sensör keşfi":"Mevcut uçuşu da içeren tanımlayıcı analiz. Korelasyonlar öngörü başarısı olarak yorumlanmamalıdır.",
}
for key in ("Batch ve dropout","Öğrenme oranı","Arşiv seed"):
    NOTES[key]="Arşiv taraması • Altı motor • Kayıtlı CSV ve Excel eşleşti. Erken durdurma ayrıntıları bu kayıtlardan doğrulanamıyor."
for key in ("Ölçekleme","Ölçek motorları","Seed ve ölçek","Ölçek kayıtları"):
    NOTES[key]="4+1+1 • İç motor erken durdurmada, dış motor puanlamada. Üç seed eşit ağırlıklı. Toplu SS 18 gözlemden hesaplanır."
for key in ("Kayıp","Kayıp motorları"):
    NOTES[key]="5+1 • val_mae • Seed 42 • Referans aynı koşullarda yeniden eğitilen MSE. Huber δ = 1 standart RUL birimi."
for key in ("Özellik","Özellik motorları"):
    NOTES[key]="5+1 • val_loss • Seed 42 • A modeli yalnızca bir kez sayıldı. Geçmiş ve sapma iki farklı 20 kanallı modeldir."


def export(dest):
    tabs = collect()
    book = Workbook()
    book.remove(book.active)
    overview = [
        ("Önerilen aday","Vanilla LSTM 32, dropout 0,2, MSE ve standart RUL. 18 kanal, pencere 256, stride 1024. Bağımsız test puanı yok."),
        ("Arşiv • 5+1","Seed 42 referansı MAE 4,750 ve RMSE 6,613. En düşük MAE, dropout 0,1 ile 4,739. En düşük RMSE için 0,2 korundu."),
        ("Ölçekleme • 4+1+1","18 eşleşmede iki hata da düştü. İç motor epoch seçimini, dış motor değerlendirmeyi sağlar."),
        ("Kayıp • 5+1","Ortak val_mae ölçütünde Huber, yeniden eğitilen MSE’ye göre ortalama MAE’yi %0,93 azalttı. Tek seed."),
        ("Özellik • 5+1","Geçmiş ve ilk uçuş sapması ortalama hatayı artırdı. İki ek kanal birlikte sınandı."),
        ("Okuma kuralı","Yalnız aynı sayfadaki eşdeğer koşulları kıyaslayın. MAE ve RMSE çevrimdir. SS örnek standart sapmasıdır. n gözlem sayısıdır."),
        ("Sınırlar","5+1 protokolünde doğrulama motoru epoch seçimine de katılır. Motorlar arası eğitim kümeleri örtüşür. Sonuçlar betimseldir."),
        ("Kaynaklar","processed/experiments ile reports altındaki kayıtlar. Ayrıntılı denetim ve dosya yolları reporting/final_analysis.py içinde.")
    ]
    add_table(book,"Rehber","N-CMAPSS DS02   |   LSTM araştırma özeti",
              "Geliştirme sonuçları • Protokoller kendi içlerinde değerlendirildi. Test motorları kullanılmadı.",
              ["Bölüm","Yorum"],[29,107],overview)
    plots = book.create_sheet("Motor grafikleri")
    plots.sheet_view.showGridLines = False
    plots.sheet_view.zoomScale = 70
    for name,t in tabs.items():
        note = NOTES.get(name,"Motor 5 ve sensör incelemesi • Tarihsel tanı deneyi. Yalnızca aynı örneklem ve bölüm kendi içinde karşılaştırılır.")
        cols = [str(c) for c in t.columns]
        widths = [max(16,len(c)+5,min(50,max(len(str(v)) for v in t[c]) + 3) if t[c].dtype.kind in 'OUS' else 16) for c in cols]
        widths[-1] += max(0,112-sum(widths))
        fmt = {i:("0.0000" if c=="learning_rate" else "0.000") for i,c in enumerate(cols,1) if t[c].dtype.kind=="f"}
        ws = add_table(book,name,name,note,cols,widths,
                       list(t.astype(object).where(t.notna(),None).itertuples(index=False,name=None)),fmt)
        ws.row_dimensions[2].height = 44
        if sum(widths)>140:
            ws.sheet_view.zoomScale = 75
    for i,key in enumerate(["Ölçek motorları","Kayıp motorları","Özellik motorları"]):
        ws = book[key]
        for j,metric in enumerate(["MAE","RMSE"]):
            chart = BarChart()
            chart.type,chart.grouping = "col","clustered"
            chart.title = f"{key} • {metric}"
            chart.width,chart.height = 19,10
            chart.legend.position = "b"
            chart.y_axis.title,chart.x_axis.title = "RUL çevrimi","Motor"
            chart.y_axis.scaling.min = 0
            chart.visible_cells_only = False
            for n,c in enumerate(tabs[key].columns,1):
                if c.startswith(metric+" "):
                    chart.add_data(Reference(ws,min_col=n,min_row=4,max_row=10),titles_from_data=True)
            chart.set_categories(Reference(ws,min_col=1,min_row=5,max_row=10))
            for series,color in zip(chart.series,("164361","008378","C65C28")):
                series.graphicalProperties.solidFill = color
            plots.add_chart(chart,("A" if not j else "O")+str(1+22*i))
    for i,(name,start,category) in enumerate([("Mimari",2,1),("RUL aralıkları",3,1),
                                            ("Basınç",3,2),("Stride 256",3,1)]):
        ws = book[name]
        chart = BarChart()
        chart.type, chart.grouping = "col","clustered"
        chart.title = "Basınç • yalnız Motor 2" if name=="Basınç" else name
        chart.width, chart.height = 19,10
        chart.legend.position = "b"
        chart.y_axis.title = "RUL çevrimi"
        chart.y_axis.scaling.min = 0
        chart.visible_cells_only = False
        chart.add_data(Reference(ws,min_col=start,max_col=start+1,min_row=4,max_row=ws.max_row),
                       titles_from_data=True)
        chart.set_categories(Reference(ws,min_col=category,min_row=5,max_row=ws.max_row))
        for series,color in zip(chart.series,("164361","008378")):
            series.graphicalProperties.solidFill = color
        plots.add_chart(chart,("A" if i%2==0 else "O")+str(67+22*(i//2)))
    return save_report(book,dest)


