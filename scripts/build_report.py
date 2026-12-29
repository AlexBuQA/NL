"""Пересборка аналитического PDF из сохранённых результатов ноутбука.

Запуск из корня проекта:
    python scripts/build_report.py

Скрипт не обучает модели и не скачивает данные. Он использует только
results/summary.json, results/tables и results/figures. Пути к шрифтам
кроссплатформенные: DejaVu Sans берётся из установленного matplotlib.
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

import matplotlib
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
OUTPUT = ROOT / "report" / "Аналитический_отчет_NLP.pdf"

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVu", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFontFamily(
    "DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu", boldItalic="DejaVu-Bold"
)

styles = getSampleStyleSheet()
BODY = ParagraphStyle(
    "Body", parent=styles["BodyText"], fontName="DejaVu", fontSize=8.1,
    leading=10.2, spaceAfter=4, textColor=colors.HexColor("#222222"),
)
SMALL = ParagraphStyle(
    "Small", parent=BODY, fontSize=7.1, leading=8.9, spaceAfter=3,
)
TITLE = ParagraphStyle(
    "TitleCustom", parent=BODY, fontName="DejaVu-Bold", fontSize=15,
    leading=18, alignment=TA_CENTER, spaceAfter=5, textColor=colors.HexColor("#18324B"),
)
SUBTITLE = ParagraphStyle(
    "Subtitle", parent=BODY, fontSize=8, leading=10, alignment=TA_CENTER,
    textColor=colors.HexColor("#555555"), spaceAfter=8,
)
H1 = ParagraphStyle(
    "H1Custom", parent=BODY, fontName="DejaVu-Bold", fontSize=12.2,
    leading=15, spaceBefore=0, spaceAfter=6, textColor=colors.HexColor("#18324B"),
    keepWithNext=True,
)
H2 = ParagraphStyle(
    "H2Custom", parent=BODY, fontName="DejaVu-Bold", fontSize=9.2,
    leading=11.5, spaceBefore=3, spaceAfter=4, textColor=colors.HexColor("#18324B"),
    keepWithNext=True,
)
CAPTION = ParagraphStyle(
    "Caption", parent=SMALL, fontSize=6.8, leading=8.2, alignment=TA_CENTER,
    textColor=colors.HexColor("#555555"), spaceAfter=5,
)
TABLE_TEXT = ParagraphStyle(
    "TableText", parent=BODY, fontSize=6.6, leading=7.9, spaceAfter=0,
)
TABLE_HEAD = ParagraphStyle(
    "TableHead", parent=TABLE_TEXT, fontName="DejaVu-Bold",
)
REFERENCE = ParagraphStyle(
    "Reference", parent=SMALL, fontSize=6.7, leading=8.2, leftIndent=12,
    firstLineIndent=-12, spaceAfter=2,
)


def esc(value: object) -> str:
    return html.escape(str(value), quote=False)


def p(text: str, style: ParagraphStyle = BODY) -> Paragraph:
    return Paragraph(text, style)


def table(rows: list[list[object]], widths: list[float], font_size: float = 6.6,
          aligns: dict[int, str] | None = None) -> Table:
    body_style = ParagraphStyle("TableBodyDynamic", parent=TABLE_TEXT, fontSize=font_size,
                                leading=font_size * 1.2)
    head_style = ParagraphStyle("TableHeadDynamic", parent=body_style, fontName="DejaVu-Bold")
    cooked = []
    for ridx, row in enumerate(rows):
        style = head_style if ridx == 0 else body_style
        cooked.append([cell if isinstance(cell, Paragraph) else Paragraph(esc(cell), style)
                       for cell in row])
    result = Table(cooked, colWidths=widths, repeatRows=1, hAlign="LEFT")
    commands = [
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.HexColor("#333333")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.55, colors.HexColor("#555555")),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.HexColor("#333333")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2.3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.3),
    ]
    for col, alignment in (aligns or {}).items():
        commands.append(("ALIGN", (col, 1), (col, -1), alignment))
    result.setStyle(TableStyle(commands))
    return result


def figure(name: str, width: float, max_height: float | None = None) -> Image:
    path = FIGURES / name
    with PILImage.open(path) as im:
        px_w, px_h = im.size
    height = width * px_h / px_w
    if max_height is not None and height > max_height:
        height = max_height
        width = height * px_w / px_h
    result = Image(str(path), width=width, height=height)
    result.hAlign = "CENTER"
    return result


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#AAAAAA"))
    canvas.setLineWidth(0.35)
    canvas.line(doc.leftMargin, 0.92 * cm, A4[0] - doc.rightMargin, 0.92 * cm)
    canvas.setFont("DejaVu", 6.6)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(doc.leftMargin, 0.52 * cm, "Александра Бужор · Итоговый проект NLP · seed = 42")
    canvas.drawRightString(A4[0] - doc.rightMargin, 0.52 * cm, f"Страница {doc.page} из 4")
    canvas.restoreState()


def short_topics(value: str, topics: int = 2, words: int = 6) -> str:
    """Ограничение по целым словам, а не по символам."""
    parts = str(value).split("|")[:topics]
    return " | ".join(" ".join(part.strip().split(", ")[:words]) for part in parts)


def main() -> None:
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(TABLES / "all_classification_metrics.csv")
    det_validation = pd.read_csv(TABLES / "t1_detection_validation.csv")
    int_validation = pd.read_csv(TABLES / "t1_interpretation_validation.csv")
    t2_validation = pd.read_csv(TABLES / "t2_validation_selection.csv")
    pooled = pd.read_csv(TABLES / "t3_pooled_models_vs_kmeans_baseline.csv")
    channels = pd.read_csv(TABLES / "t3_channel_profiles_and_coherence.csv")
    slices = pd.read_csv(TABLES / "t2_sentiment_error_slice_rates.csv")

    k = summary["kowit"]
    r = summary["restaurants"]
    t = summary["telegram"]
    story = []

    # Страница 1: постановка, данные и предобработка.
    story += [
        p("Аналитический отчёт: исследование классических методов обработки естественного языка", TITLE),
        p("Александра Бужор · Telegram: @Angry_C_F_O · Репозиторий: github.com/AlexBuQA/NL", SUBTITLE),
        p("<b>Цель и протокол.</b> Проверены все три задачи: детекция и интерпретация языковой игры, "
          "аспектная тональность отзывов и тематический дрейф новостей. Сравниваются предобработка, "
          "разреженные и плотные признаки, классы моделей, качество и время. seed = 42; внешний test = 20%. "
          "Векторизаторы и эмбеддинги обучаются на соответствующем train. Итоговые конфигурации выбираются "
          "по внутренней validation; полные тестовые таблицы сохранены отдельно как сравнительный эксперимент."),
        p("Гипотезы и проверяемые ожидания", H2),
        table([
            ["Задача", "Гипотеза", "Ориентир задания"],
            ["1. KoWit-24", "Поверхностная лексика частично отделяет игру; тип игры требует контекста и знаний; подводка может снять неоднозначность.", "Detection F1 = 0,64; interpretation macro-F1 = 0,30-0,45"],
            ["2. Отзывы", "Упоминание аспекта выражено лексически; тональность осложнена смешанными аргументами и редким нейтральным классом.", "Упоминание F1 = 0,74-0,75; тональность macro-F1 = 0,45-0,57"],
            ["3. Telegram", "NMF и LDA выделяют читаемые темы, но C_v зависит от среза и не измеряет содержательную истинность.", "Coherence C_v = 0,46-0,71; среднее около 0,58"],
        ], [2.4 * cm, 10.6 * cm, 5.2 * cm], 6.7),
        Spacer(1, 5),
        p("Данные, EDA и качество разметки", H2),
        table([
            ["Корпус", "Объём и структура", "Дисбаланс и дефекты"],
            ["KoWit-24", f"{k['n']} заголовка, lead и annotations; вложенные списки развёрнуты.", f"Игра / нет: {k['n_positive']} / {k['n_negative']}; типов от 23 до 370; несколько механизмов у {k['multi_mechanism_share']:.1%}."],
            ["Ресторанные отзывы", f"{r['n']} отзывов; оценки general, food, interior, service; «» → NaN.", "0 = аспект не упомянут, а не негатив. У general нули составляют 93,2%; остальные значения преимущественно 1-5 - аномалия документирована."],
            ["Telegram-новости", f"{t['n_raw']} записей, {t['date_min'][:10]} - {t['date_max'][:10]}; после фильтров {t['n_clean']}.", "Неравная плотность выгрузки; топ-8 каналов сравниваются отдельно; средняя доля латинских слов 1,7%."],
        ], [2.8 * cm, 7.2 * cm, 8.2 * cm], 6.5),
        Spacer(1, 4),
        figure("t1_eda.png", 11.2 * cm, 7.3 * cm),
        p("Рис. 1. EDA KoWit-24: почти идеальный баланс бинарной метки и выраженный дисбаланс типов игры.", CAPTION),
        p("<b>Предобработка.</b> Для коротких заголовков - pymorphy3 и прямое сравнение raw / lemma; "
          "для больших корпусов - Snowball stemmer. В отзывах SENTIMENT_STOP и явный preserve сохраняют "
          "«не», «ни», «нет» и «но»: в готовом корпусе найдено соответственно 156 208, 8 778, 12 016 и 59 159 токенов. "
          "Для Telegram дополнительно удаляются служебные призывы и подписи каналов."),
        PageBreak(),
    ]

    # Страница 2: KoWit-24.
    det = metrics[metrics.subtask == "detection"].copy()
    det_order = [
        "Majority (baseline)", "Правила: кавычки и ключевые слова",
        "TF-IDF raw word + LogReg", "TF-IDF lemma word + LogReg",
        "TF-IDF char + LogReg", "Word2Vec mean + LogReg",
        "FastText mean + LogReg", "Headline + lead TF-IDF + LogReg",
    ]
    det_rows = [["Метод", "F1", "Macro-F1", "fit+pred, с"]]
    for method in det_order:
        row = det[det.method == method].iloc[0]
        det_rows.append([method, f"{row.f1:.3f}", f"{row.f1_macro:.3f}", f"{row.fit_predict_sec:.2f}"])
    interp = metrics[metrics.subtask == "interpretation"].copy().sort_values("f1", ascending=False)
    interp_rows = [["Метод", "Macro-F1", "Weighted-F1", "Accuracy"]]
    for _, row in interp.iterrows():
        interp_rows.append([row.method, f"{row.f1:.3f}", f"{row.f1_weighted:.3f}", f"{row.accuracy:.3f}"])

    story += [
        p("Задача 1. Языковая игра: результаты и границы классического NLP", H1),
        p(f"<b>Итоговая детекция выбрана только по validation:</b> {esc(k['det_best_method'])} "
          f"(validation F1 = {det_validation.iloc[0].validation_metric:.4f}; итоговый test F1 = {k['det_best_f1']:.3f}). "
          f"Максимум сравнительной тестовой сетки - {det.f1.max():.3f} у TF-IDF lemma word + LogReg; "
          "это сравнение конфигураций, а не независимая оценка после отбора. Заголовок и подводка "
          "лемматизируются одинаково, поэтому эффект контекста не смешан с другой предобработкой."),
        p("Детекция: сравнительная тестовая таблица", H2),
        table(det_rows, [9.6 * cm, 2.1 * cm, 2.6 * cm, 2.6 * cm], 6.6,
              {1: "RIGHT", 2: "RIGHT", 3: "RIGHT"}),
        Spacer(1, 4),
        p(f"<b>Интерпретация.</b> По validation выбран {esc(k['int_best_method'])}: "
          f"validation macro-F1 = {int_validation.iloc[0].validation_metric:.4f}; итоговый test macro-F1 = "
          f"<b>{k['int_best_macro_f1']:.3f}</b>. Это ниже ориентира 0,30-0,45 и является содержательным "
          "отрицательным результатом. W2V и FastText этой подзадачи обучены строго на itr; тексты ite в их обучение не входили."),
        table(interp_rows, [8.5 * cm, 3.0 * cm, 3.4 * cm, 2.8 * cm], 6.4,
              {1: "RIGHT", 2: "RIGHT", 3: "RIGHT"}),
        Spacer(1, 3),
        figure("t1_interpretation_confusion.png", 17.4 * cm, 6.6 * cm),
        p("Рис. 2. Сравнение методов интерпретации и матрица ошибок validation-выбранной модели.", CAPTION),
        p(f"<b>Что объясняют цифры и ошибки.</b> Лемматизация почти не меняет детекцию: raw F1 = {k['det_tfidf_raw_f1']:.3f}, "
          f"lemma F1 = {k['det_tfidf_lemma_f1']:.3f}. Символьный LogReg даёт {k['det_char_logreg_f1']:.3f}; "
          f"средние W2V и FastText - {k['det_w2v_f1']:.3f} и {k['det_ft_f1']:.3f}. "
          f"Подводка в validation-выбранной конфигурации даёт test F1 = {k['det_context_f1']:.3f}, поэтому автоматического выигрыша "
          "от контекста нет. Средние плотные векторы теряют порядок слов и редкие культурные отсылки. "
          "FP чаще связаны с метафорами, именами и кавычками; FN - с заголовками, которые становятся игрой "
          "только в контексте. В интерпретации конкурируют Reference / Collocation и Polysemy / Homonymy; "
          "редкие классы содержат единицы-десятки примеров."),
        p("<b>Бонус: LLM из Table 5 Baranov et al. (2025).</b> GPT-4o с extended prompt: detection P/R = "
          "0,65/0,88; interpretation recall manual / auto = 0,48/0,43. Эти значения нельзя напрямую сравнивать "
          "с нашими F1: другой размер теста, вход с lead и иная метрика интерпретации. LLM даёт контекст и "
          "знания, но чувствительна к промпту, модерации и галлюцинациям референса."),
        PageBreak(),
    ]

    # Страница 3: отзывы.
    mention_rows = [["Аспект", "Validation-выбранный метод", "Val F1", "Test F1", "Test macro-F1"]]
    for aspect in ["food", "interior", "service"]:
        item = r["mention_best"][aspect]
        mention_rows.append([aspect, item["method"], f"{item['val_f1']:.3f}", f"{item['f1']:.3f}", f"{item['f1_macro']:.3f}"])
    sent_rows = [["Аспект", "Validation-выбранный метод", "Val macro-F1", "Test macro-F1", "Accuracy", "F1 нейтр.", "Recall нейтр."]]
    for aspect in ["food", "interior", "service"]:
        item = r["sent_best"][aspect]
        sent_rows.append([aspect, item["method"], f"{item['val_macro_f1']:.3f}", f"{item['macro_f1']:.3f}",
                          f"{item['accuracy']:.3f}", f"{item['neutral_f1']:.3f}", f"{item['neutral_recall']:.3f}"])
    interior_slices = slices[slices.aspect == "interior"].set_index("error_slice")
    implicit = interior_slices.loc["Без явного словаря interior"]
    contrast = interior_slices.loc["Контраст «но/однако»"]
    prep = pd.DataFrame(r["prep_raw_vs_stem"])

    story += [
        p("Задача 2. Аспектная тональность: локальная цель против вектора всего отзыва", H1),
        p("Для упоминания оценка 1-10 противопоставляется 0; «» исключён. Тональность считается только "
          "на упомянутых аспектах: 0 = оценки 1-4 (негатив), 1 = 5 (нейтрально), 2 = 6-10 (позитив). "
          "Балансировка классов необходима из-за редкой оценки 5. Итоговые модели выбраны по внутренней "
          "validation, затем переобучены на train и один раз оценены на test."),
        p("Детекция упоминания: итоговые модели", H2),
        table(mention_rows, [2.0 * cm, 7.3 * cm, 2.1 * cm, 2.1 * cm, 2.7 * cm], 6.6,
              {2: "RIGHT", 3: "RIGHT", 4: "RIGHT"}),
        Spacer(1, 4),
        p("<b>Интерпретация детекции.</b> Высокий положительный F1 частично обусловлен prevalence: "
          "упомянутый аспект составляет около 70-82% размеченных строк. Majority получает F1 около 0,82, "
          "но лишь около 0,41 macro-F1. Поэтому добавленная ценность модели оценивается также по macro-F1 "
          "и сравнению со словарными правилами, а не только по превышению ориентира 0,75."),
        p("Тональность: итоговые модели после validation-отбора", H2),
        table(sent_rows, [1.6 * cm, 5.7 * cm, 2.0 * cm, 2.1 * cm, 1.8 * cm, 1.7 * cm, 2.0 * cm], 5.9,
              {2: "RIGHT", 3: "RIGHT", 4: "RIGHT", 5: "RIGHT", 6: "RIGHT"}),
        Spacer(1, 3),
        figure("t2_sentiment_confusion.png", 17.5 * cm, 5.0 * cm),
        p("Рис. 3. Матрицы ошибок итоговых моделей тональности, выбранных по validation.", CAPTION),
        p(f"<b>Предобработка и время.</b> Контроль на interior: raw word TF-IDF + LogReg - F1 = "
          f"{prep.iloc[0].F1:.3f}; Snowball с сохранёнными отрицаниями - F1 = {prep.iloc[1].F1:.3f}. "
          "Полные таблицы метод × метрика × fit/predict × время векторизации сохранены в results/tables; "
          "в ноутбук выведены полные таблицы детекции и тональности."),
        p("<b>Типы ошибок.</b> (1) смешанный аспектный контекст - похвала блюду и критика сервиса в одном "
          "тексте; (2) нейтральная оценка 5 смешивается с мягким позитивом и сдержанным негативом; "
          "(3) конструкции «но», «однако», «зато»; (4) косвенный interior через свет, музыку и атмосферу; "
          "(5) длинные отзывы, где аспектная фраза теряется. Для interior доля ошибок без явного словаря "
          f"аспекта - <b>{implicit.error_rate:.1%}</b> против {implicit.overall_error_rate:.1%} по всем примерам "
          f"аспекта; при противопоставлении - {contrast.error_rate:.1%}. Примеры и все срезы ошибок сохранены в CSV."),
        p("<b>Вывод.</b> Ограниченный результат тональности ожидаем: модель классифицирует весь документ, "
          "а целевая оценка относится к одному аспекту. class_weight повышает recall нейтрального класса "
          "ценой ложных срабатываний, поэтому accuracy не является главной метрикой. Для практического "
          "улучшения нужна аспектная локализация контекста, а не просто более сложный классификатор."),
        PageBreak(),
    ]

    # Страница 4: Telegram, общие выводы и источники.
    pooled_rows = [["Модель (6 тем)", "C_v", "Silhouette TF-IDF", "fit + C_v, с"]]
    for _, row in pooled.iterrows():
        pooled_rows.append([row.method, f"{row.coherence_c_v:.3f}", f"{row.silhouette_tfidf:.3f}", f"{row.fit_coh_sec:.1f}"])
    channel_rows = [["Канал", "C_v", "Long max", "Ведущие слова двух тем (без обрыва слов)"]]
    for _, row in channels.iterrows():
        channel_rows.append([row.channel, f"{row.coherence_c_v:.3f}", f"{row.mean_max_topic_share:.2f}",
                             short_topics(row.top3_topics)])

    story += [
        p("Задача 3. Тематический дрейф, выводы и ограничения", H1),
        p(f"Построено {t['n_periods']} срезов от 2020 до 2024-Q4; в каждом NMF и LDA выделяют по 6 тем. "
          "Модель среза обучается на детерминированной подвыборке до 3 500 документов, малые срезы используются "
          "целиком. Соседние наборы тем сопоставляются венгерским алгоритмом по cosine top-20 слов."),
        table(pooled_rows, [5.4 * cm, 2.5 * cm, 4.4 * cm, 3.2 * cm], 6.7,
              {1: "RIGHT", 2: "RIGHT", 3: "RIGHT"}),
        Spacer(1, 4),
        p(f"Средняя C_v по срезам: NMF = <b>{t['nmf_coherence_mean']:.3f}</b>, LDA = <b>{t['lda_coherence_mean']:.3f}</b>. "
          f"Средний matched cosine соседних наборов: NMF = {t['adj_match_mean']['NMF']:.3f}, "
          f"LDA = {t['adj_match_mean']['LDA']:.3f}. Низкий matched cosine означает смену словаря или тем, "
          "но не доказывает исчезновение социально-экономической повестки."),
        figure("t3_coherence_and_topic_drift.png", 18.0 * cm, 4.9 * cm),
        p("Рис. 4. Когерентность по периодам и устойчивость сопоставленных тем.", CAPTION),
        p(f"<b>Каналы.</b> Диапазон C_v = {t['channel_coherence_range'][0]:.3f}-{t['channel_coherence_range'][1]:.3f}; "
          f"выше всего у «{esc(t['channel_highest'])}», ниже всего у {esc(t['channel_lowest'])}."),
        table(channel_rows, [3.1 * cm, 1.2 * cm, 1.6 * cm, 11.8 * cm], 5.8,
              {1: "RIGHT", 2: "RIGHT"}),
        Spacer(1, 5),
        p("Общие выводы, сравнительная граница и ограничения", H2),
        p("<b>Что сработало:</b> разреженный TF-IDF с линейными классификаторами остаётся сильной, быстрой "
          "и объяснимой базой; словарные baseline показывают реальную добавленную ценность обучения; явные "
          "срезы и сопоставление тем позволяют обсуждать дрейф, а не только перечислять топ-слова. "
          "<b>Что сработало ограниченно:</b> W2V/FastText с нуля на коротких текстах, плоский трёхклассовый "
          "сигнал нейтральной тональности и интерпретация типа каламбура без семантического знания."),
        p("<b>Ограничения:</b> первый механизм упрощает мульти-аннотации KoWit; площадка и автор стиля "
          "ограничивают перенос; разметка отзывов содержит шум; стеммы объединяют значения; темы зависят "
          "от геометрии модели, C_v - от топ-слов и корпуса; временные объёмы Telegram не являются "
          "репрезентативным рядом новостной активности. Для двусмысленности, отсылок и аспектной локализации "
          "следующий шаг - контекстные модели / LLM с отдельной validation и ручной проверкой."),
        p("<b>Источники.</b>", SMALL),
        p("[1] Baranov A., Palatkina A., Makovka Yu., Braslavski P. <i>KoWit-24: A Richly Annotated Dataset "
          "of Wordplay in News Headlines</i>. arXiv:2503.01510 / RANLP 2025, Table 5.", REFERENCE),
        p("[2] Hugging Face: Humor-Research/KoWit-24; blinoff/restaurants_reviews; "
          "ScoutieAutoML/russian-news-telegram-dataset.", REFERENCE),
        p("Все таблицы, графики, примеры ошибок и summary.json сформированы выполненным ноутбуком. "
          "PDF пересобирается из этих сохранённых результатов без повторного обучения.", SMALL),
    ]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=A4, leftMargin=1.25 * cm, rightMargin=1.25 * cm,
        topMargin=1.15 * cm, bottomMargin=1.25 * cm,
        title="Аналитический отчёт: исследование классических методов NLP",
        author="Александра Бужор", subject="Итоговый проект по обработке естественного языка",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Отчёт сохранён: {OUTPUT}")


if __name__ == "__main__":
    main()
