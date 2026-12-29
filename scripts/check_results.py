"""Проверка комплектности и согласованности сохранённых результатов.

Запуск из корня проекта:
    python scripts/check_results.py

Проверка не скачивает данные и не обучает модели. Она подтверждает целостность
артефактов и согласованность ключевых метрик, но не заменяет полный Run All.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

REQUIRED = [
    ROOT / "NLP_final_project.ipynb",
    ROOT / "README.md",
    ROOT / "run_notebook.py",
    ROOT / "requirements.txt",
    ROOT / ".gitignore",
    ROOT / "scripts" / "build_report.py",
    ROOT / "report" / "Аналитический_отчет_NLP.pdf",
    RESULTS / "summary.json",
    TABLES / "all_classification_metrics.csv",
    TABLES / "t1_detection_validation.csv",
    TABLES / "t1_interpretation_validation.csv",
    TABLES / "t2_validation_selection.csv",
    TABLES / "t2_sentiment_error_slice_rates.csv",
    TABLES / "t2_sentiment_error_examples.csv",
    TABLES / "t3_pooled_models_vs_kmeans_baseline.csv",
    TABLES / "t3_slice_topics_metrics.csv",
    TABLES / "t3_channel_profiles_and_coherence.csv",
]
REQUIRED += [FIGURES / name for name in [
    "t1_eda.png",
    "t1_detection_comparison.png",
    "t1_interpretation_confusion.png",
    "t2_eda.png",
    "t2_sparse_vs_dense.png",
    "t2_sentiment_confusion.png",
    "t3_eda_periods_channels.png",
    "t3_coherence_and_topic_drift.png",
    "t3_channels_coherence_similarity.png",
]]


def close(actual: float, expected: float, tol: float = 1e-10) -> None:
    assert abs(float(actual) - float(expected)) <= tol, (actual, expected)


def main() -> None:
    missing = [str(path.relative_to(ROOT)) for path in REQUIRED if not path.exists() or path.stat().st_size == 0]
    assert not missing, f"Отсутствуют или пусты файлы: {missing}"

    notebook_path = ROOT / "NLP_final_project.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    execution_counts = [cell.get("execution_count") for cell in code_cells]
    assert execution_counts == list(range(1, len(code_cells) + 1)), execution_counts
    errors = []
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            ast.parse("".join(cell.get("source", [])))
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                errors.append((index, output.get("ename"), output.get("evalue")))
    assert not errors, f"Ошибки в outputs: {errors}"
    required_output_cells = [5, 6, 8, 9, 11, 13, 15, 16, 18, 19, 20, 21, 23, 25, 26, 28, 29, 30, 31, 32, 34]
    empty_outputs = [index for index in required_output_cells if not notebook["cells"][index].get("outputs")]
    assert not empty_outputs, f"Пустые outputs в обязательных ячейках: {empty_outputs}"

    full_source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    for obsolete in ["if False", "E2_te_all", "best=max(candidates", "F1=1"]:
        assert obsolete not in full_source, f"Остался устаревший фрагмент: {obsolete}"
    for required_code in [
        "SENTIMENT_STOP = BASE_STOP - {'не', 'ни', 'нет', 'но'}",
        "restaurants_stem_v4_preserve_negations.pkl",
        "select_by_validation",
        "'Range': f'bytes={existing}-'",
        "interp_emb_tokens = [wp_norm[i].split() for i in itr]",
        "save_table(sent_error_summary_df, 't2_sentiment_error_slice_rates.csv')",
        "Плотные представления документов - нормированные документно-тематические распределения `W`",
        "Содержательный baseline - TF-IDF + KMeans",
    ]:
        assert required_code in full_source, f"Не найден обязательный фрагмент: {required_code}"
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    for package in ["numpy", "pandas", "scikit-learn", "pymorphy3", "gensim", "pyarrow", "nbclient", "reportlab", "pypdf"]:
        assert package in requirements, f"В requirements.txt нет {package}"

    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    assert summary["seed"] == 42
    assert summary["fast_mode"] is False
    metrics = pd.read_csv(TABLES / "all_classification_metrics.csv")
    assert len(metrics) == 63, len(metrics)
    assert metrics["fit_predict_sec"].notna().all()

    k = summary["kowit"]
    det = metrics[(metrics.subtask == "detection") & (metrics.method == k["det_best_method"])].iloc[0]
    close(det.f1, k["det_best_f1"])
    interp = metrics[(metrics.subtask == "interpretation") & (metrics.method == k["int_best_method"])].iloc[0]
    close(interp.f1, k["int_best_macro_f1"])

    det_validation = pd.read_csv(TABLES / "t1_detection_validation.csv")
    int_validation = pd.read_csv(TABLES / "t1_interpretation_validation.csv")
    assert det_validation.iloc[0].method == k["det_best_method"]
    assert int_validation.iloc[0].method == k["int_best_method"]
    assert det_validation.validation_metric.is_monotonic_decreasing
    assert int_validation.validation_metric.is_monotonic_decreasing

    t2_validation = pd.read_csv(TABLES / "t2_validation_selection.csv")
    assert len(t2_validation) == 6
    for aspect, item in summary["restaurants"]["mention_best"].items():
        row = t2_validation[(t2_validation.subtask == "mention") & (t2_validation.aspect == aspect)].iloc[0]
        assert row.method == item["method"]
        close(row.val, item["val_f1"], 5e-5)
        close(row.test, item["f1"], 5e-5)
    for aspect, item in summary["restaurants"]["sent_best"].items():
        row = t2_validation[(t2_validation.subtask == "sentiment") & (t2_validation.aspect == aspect)].iloc[0]
        assert row.method == item["method"]
        close(row.val, item["val_macro_f1"], 5e-5)
        close(row.test, item["macro_f1"], 5e-5)

    pooled = pd.read_csv(TABLES / "t3_pooled_models_vs_kmeans_baseline.csv")
    assert len(pooled) == 3
    assert pooled.fit_coh_sec.notna().all()
    slice_topics = pd.read_csv(TABLES / "t3_slice_topics_metrics.csv")
    assert len(slice_topics) == 24
    assert slice_topics.method_fit_coh_sec.notna().all()
    assert slice_topics.vectorization_sec.notna().all()

    pdf_path = ROOT / "report" / "Аналитический_отчет_NLP.pdf"
    pdf = PdfReader(str(pdf_path))
    assert len(pdf.pages) == 4, len(pdf.pages)
    for page in pdf.pages:
        width = float(page.mediabox.width)
        height = float(page.mediabox.height)
        assert abs(width - 595.28) < 1 and abs(height - 841.89) < 1, (width, height)
    pdf_text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    assert not re.search(r"[\u2014\u2013\u2212\u2012\u2015]", pdf_text), "В PDF осталось длинное или среднее тире"
    assert not re.search(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\u2500-\u257F]", pdf_text), "В PDF остался декоративный символ"
    dynamic_phrases = [
        f"{item['macro_f1']:.3f}" for item in summary["restaurants"]["sent_best"].values()
    ]
    dynamic_phrases.append(f"{summary['telegram']['lda_coherence_mean']:.3f}")
    for phrase in [
        "Аналитический отчёт",
        "Итоговая детекция выбрана только по validation",
        "без обрыва слов",
        *dynamic_phrases,
    ]:
        assert phrase in pdf_text, f"В PDF не найдено: {phrase}"

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    report_link = "[Аналитический отчёт (PDF)](report/Аналитический_отчет_NLP.pdf)"
    assert report_link in readme, "В README нет прямой ссылки на аналитический отчёт"

    # Типографская проверка всех редактируемых текстовых файлов проекта.
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts or ".venv" in path.parts or path.suffix.lower() in {".png", ".pdf", ".pkl", ".parquet"}:
            continue
        if "data" in path.relative_to(ROOT).parts:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        assert not re.search(r"[\u2014\u2013\u2212\u2012\u2015]", text), f"Длинное или среднее тире: {path}"
        assert not re.search(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\u2500-\u257F]", text), f"Emoji или декоративный символ: {path}"

    print("OK: файлы, синтаксис, execution_count, outputs, метрики и PDF согласованы.")
    print(f"Ноутбук: {len(code_cells)} code cells, ошибок в outputs нет.")
    print(f"Классификация: {len(metrics)} строк; тематические срезы: {len(slice_topics)} строк.")
    print("PDF: 4 страницы A4; ключевые результаты найдены в извлечённом тексте.")
    print("Важно: это проверка сохранённых артефактов, а не повторный полный расчёт.")


if __name__ == "__main__":
    main()
