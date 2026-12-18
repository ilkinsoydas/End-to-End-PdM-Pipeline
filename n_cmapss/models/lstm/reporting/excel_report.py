"""Excel reporting utilities. Importing this module never initializes TensorFlow."""
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
from uuid import uuid4

from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter as letter

REPORT_DIR = Path(__file__).resolve().parents[3] / "reports" / "target_scaling"
METRICS = ("mae", "rmse", "best_epoch", "training_seconds")
LABELS = ("MAE (çevrim)", "RMSE (çevrim)", "En iyi epoch", "Süre (sn)")
NAVY, TEAL, GOLD = "183451", "007873", "BC571F"


def add_table(book, name, title, note, headers, widths, rows, formats=None):
    """Create a filterable worksheet with frozen headers and explicit units."""
    ws = book.create_sheet(name)
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "B5"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.print_title_rows = "1:4"
    for j, width in enumerate(widths, 1):
        ws.column_dimensions[letter(j)].width = width
    for i, text, bg, fg in [(1, title, NAVY, "FFFFFF"), (2, note, "DDEEF1", NAVY)]:
        ws.merge_cells(start_row=i, end_row=i, start_column=1, end_column=len(widths))
        cell = ws.cell(i, 1, text)
        cell.fill = PatternFill("solid", fgColor=bg)
        cell.font = Font(name="Calibri", size=15 if i == 1 else 11, bold=i == 1, color=fg)
        cell.alignment = Alignment(vertical="center", wrap_text=True, indent=1)
        ws.row_dimensions[i].height = 36
    ws.row_dimensions[3].height = 6
    for i, row in enumerate([headers, *rows], 4):
        ws.row_dimensions[i].height = 38 if i == 4 else 30
        for j, value in enumerate(row, 1):
            c = ws.cell(i, j, value)
            color = TEAL if i == 4 else ("EFF5F8" if i % 2 else "FFFFFF")
            c.fill = PatternFill("solid", fgColor=color)
            c.font = Font(name="Calibri", size=11, bold=i == 4 or j == 1,
                          color="FFFFFF" if i == 4 else NAVY)
            c.alignment = Alignment(vertical="center", wrap_text=True,
                                    horizontal="left" if c.data_type == "s" else "center")
            if i > 4 and formats and j in formats:
                c.number_format = formats[j]
    ws.auto_filter.ref = f"A4:{letter(len(headers))}{ws.max_row}"
    return ws


def add_chart(ws, source, anchor, title, unit, columns, names, first, last,
              category=1, line=False):
    chart = LineChart() if line else BarChart()
    if not line:
        chart.type = "col"
        chart.grouping = "clustered"
    chart.title = title
    chart.width, chart.height = 16, 9
    chart.legend.position = "b"
    chart.y_axis.title = unit
    chart.y_axis.scaling.min = 0
    chart.x_axis.title = "Epoch" if line else "Dış doğrulama motoru"
    chart.visible_cells_only = False
    for col, label, color in zip(columns, names, (NAVY, GOLD)):
        chart.add_data(Reference(source, min_col=col, min_row=first, max_row=last))
        series = chart.series[-1]
        from openpyxl.chart.series import SeriesLabel
        series.tx = SeriesLabel(v=label)
        series.graphicalProperties.line.solidFill = color
        if line:
            series.smooth = False
            series.graphicalProperties.line.width = 25000
        else:
            series.graphicalProperties.solidFill = color
    chart.set_categories(Reference(source, min_col=category, min_row=first, max_row=last))
    ws.add_chart(chart, anchor)


def load_pairs(paths):
    """Reject incomplete, duplicated or mismatched paired observations."""
    pairs = {}
    seeds = set()
    for path in map(Path, paths):
        d = json.loads(path.read_text(encoding="utf-8"))
        seeds.add(d["seed"])
        fold, flag = d["fold"], d["SCALE_TARGET"]
        pair = pairs.setdefault(fold, {})
        if type(flag) is not bool or flag in pair:
            raise ValueError(f"Invalid or duplicate variant: {path}")
        loss, val = d["loss"], d["val_loss"]
        if (not val or len(loss) != len(val) or val.index(min(val)) + 1 != d["best_epoch"]
                or d["loss_units"] != ("standardized_RUL_squared" if flag else "RUL_squared")
                or not all(isfinite(x) and x >= 0 for x in loss + val + [d[k] for k in METRICS])):
            raise ValueError(f"Invalid metrics: {path}")
        pair[flag] = d
    if len(seeds) != 1:
        raise ValueError("Expected records from one seed")
    engines = (2, 5, 10, 16, 18, 20)
    for fold, pair in pairs.items():
        if not 1 <= fold <= len(engines) or len(pair) != 2:
            raise ValueError(f"Incomplete or invalid fold {fold}")
        outer, inner = engines[fold-1], engines[fold % len(engines)]
        for d in pair.values():
            if (d["outer_engine"] != outer or d["inner_engine"] != inner or
                    sorted(d["train_engines"]) != sorted(set(engines) - {inner, outer})):
                raise ValueError(f"Invalid split in fold {fold}")
    return [pairs[i] for i in sorted(pairs)]


def reduction(a, b):
    return (a - b) / a if a else None


def target_scaling_workbook(pairs):
    book = Workbook()
    book.remove(book.active)
    n = len(pairs)
    seed = pairs[0][False]["seed"]
    summary, stats = [], []
    for key, label in zip(METRICS, LABELS):
        a, b = ([p[flag][key] for p in pairs] for flag in (False, True))
        changes = [reduction(x, y) for x, y in zip(a, b) if x]
        summary.append([label, mean(a), mean(b), reduction(mean(a), mean(b)),
                        sum(y < x for x, y in zip(a, b))])
        for name, values in (("Kapalı", a), ("Açık", b), ("Azalma", changes)):
            if values:
                stats.append([label, name, len(values), mean(values),
                              stdev(values) if len(values) > 1 else None, min(values), max(values)])
    num, pct = "#,##0.000", "0.00%;[Red]-0.00%;0.00%"
    add_table(book, "Deney Özeti", "Vanilla LSTM  |  RUL standardizasyonunun etkisi",
              f"DS02   •   Seed {seed}   •   {n} motor, {2*n} eğitim   •   Kapalı ve açık sütunları motor ortalamalarıdır. Azalma, kapalı ortalamaya göre hesaplanır.",
              ["Ölçüt", "Kapalı", "Açık", "Azalma", "Azalan motor sayısı"],
              [26, 19, 19, 20, 26], summary, {2:num, 3:num, 4:pct})
    add_table(book, "Parametreler", "Deney yapılandırması",
              "Seed JSON kayıtlarından alınmıştır. Sabit ayarlar, ilgili Vanilla LSTM deney koduna dayanır.",
              ["Parametre", "Değer"], [36, 72], [
                  ("Model", "Vanilla LSTM • 32 birim • Dropout 0,2 • Dense 32 (ReLU)"),
                  ("Girdi", "256 zaman adımı × 18 kanal • Pencere kayması 1024"),
                  ("Seed", seed), ("Optimizasyon", "Adam • Öğrenme oranı 0,001 • Kayıp MSE"),
                  ("Eğitim", "En fazla 50 epoch • Batch 64 • Karıştırma açık"),
                  ("Erken durdurma", "İç doğrulama kaybı • Sabır 5 • En iyi ağırlıklara dönüş"),
                  ("Girdi ölçekleme", "StandardScaler yalnızca dört eğitim motoruna uyarlanır."),
                  ("Hedef", "Kapalı veya açık • Açıkken z = (RUL − eğitim ortalaması) / eğitim SS"),
                  ("Tahmin", "Açıkken RUL = z × eğitim SS + eğitim ortalaması")])
    splits, results, history, curves = [], [], [], []
    for i, pair in enumerate(pairs, 5):
        a, b = pair[False], pair[True]
        motor = a["outer_engine"]
        splits.append([a["fold"], ", ".join(map(str, a["train_engines"])), a["inner_engine"],
                       motor, b["target_offset"], b["target_scale"]])
        row = [motor, a["fold"]]
        for key in METRICS:
            j = len(row) + 1
            left, right = f"{letter(j)}{i}", f"{letter(j+1)}{i}"
            row.extend([a[key], b[key], f'=IF({left}=0,"",({left}-{right})/{left})'])
        results.append(row)
        for flag in (False, True):
            d = pair[flag]
            unit = "z²" if flag else "çevrim²"
            name = "Açık" if flag else "Kapalı"
            first = len(history) + 5
            for epoch, (loss, val) in enumerate(zip(d["loss"], d["val_loss"]), 1):
                history.append([motor, name, unit, epoch, loss, val,
                                "En iyi" if epoch == d["best_epoch"] else ""])
            curves.append((motor, name, unit, first, len(history) + 4))

    add_table(book, "Motor Ayrımları", "Motor bazlı doğrulama",
              "İki koşulda motorlar aynıdır. RUL ortalaması ve standart sapması (SS) yalnızca eğitim motorlarına aittir.",
              ["Fold", "Eğitim motorları", "İç doğrulama", "Dış doğrulama", "RUL ort.", "RUL SS"],
              [12, 26, 18, 18, 16, 16], splits, {5:num, 6:num})
    headers = ["Motor", "Fold"]
    formats = {}
    for label in LABELS:
        headers.extend([label + " • Kapalı", label + " • Açık", "Azalma"])
        j = len(headers)
        formats[j] = pct
        formats[j-2] = formats[j-1] = "0" if label == LABELS[2] else num
    data = add_table(book, "Motor Sonuçları", "Dış doğrulama  |  Eşleştirilmiş sonuçlar",
                     "Azalma = (kapalı − açık) / kapalı. Negatif değer artışı gösterir. En iyi epoch iç doğrulamada seçilmiştir.",
                     headers, [13, 11] + [20, 20, 15]*4, results, formats)
    data.freeze_panes = "C5"
    data.sheet_view.zoomScale = 80
    stat = add_table(book, "İstatistikler", "Motorlar arası dağılım",
                     "SS örnek standart sapmasıdır (n−1). Tek motorda boş kalır. Azalma satırları motor bazlı yüzdeleri özetler.",
                     ["Ölçüt", "Koşul", "Motor sayısı", "Ortalama", "SS", "Minimum", "Maksimum"],
                     [21, 16, 16, 17, 15, 15, 15], stats, {j:num for j in range(4,8)})
    for r in stat.iter_rows(min_row=5):
        if r[1].value == "Azalma":
            for cell in r[3:]:
                cell.number_format = pct
    hist = add_table(book, "Eğitim Geçmişi", "Epoch bazında ortalama kare hata",
                     "Her satırda eğitim ve iç doğrulama aynı ölçektedir. Farklı birimlerdeki MSE değerlerini karşılaştırmayın.",
                     ["Motor", "Ölçekleme", "Birim", "Epoch", "Eğitim MSE", "İç doğrulama MSE", "Seçim"],
                     [13, 16, 14, 12, 19, 23, 15], history, {5:"0.000000", 6:"0.000000"})
    plots = book.create_sheet("Grafikler")
    plots.sheet_view.showGridLines = False
    plots.sheet_view.zoomScale = 75
    for col in "ABCDEFGHIJKLMNOPQR":
        plots.column_dimensions[col].width = 10
    for i, label in enumerate(LABELS):
        anchor = ("A" if i%2 == 0 else "J") + str(1 + (i//2)*19)
        add_chart(plots, data, anchor, label, ("Çevrim", "Çevrim", "Epoch", "Saniye")[i],
                  (3+i*3, 4+i*3), ("Kapalı", "Açık"), 5, 4+n)
    for i, (motor, name, unit, start, end) in enumerate(curves):
        anchor = ("A" if i%2 == 0 else "J") + str(39 + (i//2)*19)
        add_chart(plots, hist, anchor, f"Motor {motor} • Ölçekleme {name.lower()}",
                  f"MSE ({unit})", (5, 6), ("Eğitim", "İç doğrulama"), start, end, 4, True)
    add_table(book, "Sınırlılıklar", "Yöntem ve sınırlılıklar",
              "Sonuçlar geliştirme motorları için geçerlidir. Bağımsız test performansı ölçülmemiştir.",
              ["Konu", "Yorum"], [30, 91], [
                  ("Ayrım", "Dört motor eğitim, bir motor erken durdurma ve bir motor nihai doğrulama için kullanılır."),
                  ("Hata ölçeği", "MAE ve RMSE dış motorda orijinal RUL çevrimleriyle hesaplanır. Kayıp eğrileri yalnızca kendi biriminde yorumlanır."),
                  ("Genellenebilirlik", "Tek seed kullanıldı. Motorlar arası SS, farklı başlangıçların etkisini ölçmez."),
                  ("Bağımlılık", "Fold’ların eğitim motorları örtüşür. İstatistikler betimseldir."),
                  ("Ağırlıklandırma", "Her motora eşit ağırlık verilir. Ortalama hataların oranı ile motor bazlı oranların ortalaması farklı olabilir."),
                  ("Süre ve epoch", "Süre donanıma ve sistem yüküne bağlıdır. Daha erken seçilen epoch tek başına daha iyi tahmin anlamına gelmez."),
                  ("Kapsam", "Önceki beş eğitim motorlu doğrulama sonuçlarıyla doğrudan karşılaştırma yapılmamalıdır.")])
    return book


def save_report(book, path):
    """Never overwrite an existing report."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        book.save(stream)
    return path


def write_target_scaling_report(paths, destination=None):
    pairs = load_pairs(paths)
    if destination is None:
        d = pairs[0][False]
        scope = f"fold{d['fold']}_" if len(pairs) == 1 else ""
        destination = REPORT_DIR / f"target_scaling_ablation_{scope}seed{d['seed']}_{uuid4().hex}.xlsx"
    return save_report(target_scaling_workbook(pairs), destination)
