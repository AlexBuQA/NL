"""Повторное выполнение ноутбука из корня проекта.

Примеры:
    python run_notebook.py
    python run_notebook.py --fast
"""
import argparse
import os
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Уменьшенные срезы задачи 3 для проверки окружения")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    os.chdir(root)
    if args.fast:
        os.environ["NLP_FAST_MODE"] = "1"
    else:
        os.environ.pop("NLP_FAST_MODE", None)

    path = root / "NLP_final_project.ipynb"
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=3600, kernel_name="python3", allow_errors=False)
    started = time.time()
    with client.setup_kernel():
        for index, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            print(f"[{time.time() - started:7.1f}s] Cell {index}", flush=True)
            client.execute_cell(cell, index)
            # Сохранение после каждой ячейки позволяет не потерять прогресс.
            tmp = path.with_suffix(".ipynb.tmp")
            nbformat.write(nb, tmp)
            tmp.replace(path)
    print(f"Готово за {time.time() - started:.0f} секунд. Выходной ноутбук: {path}")


if __name__ == "__main__":
    main()
