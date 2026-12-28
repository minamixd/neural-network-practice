# Основы нейронных сетей
Запускайте команды из этого каталога. Нужен Python 3.10+.

    python -m venv .venv
    # Linux и macOS
    source .venv/bin/activate
    # Windows PowerShell вместо предыдущей строки
    .venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

## Подготовка данных

В корне проекта выполните команды

    python make_data.py
    python -m unittest -v

Скрипт создаёт 600 пар чисел в data/input/signs.csv и 48 учебных изображений в двух подпапках. Повторный запуск заменяет демонстрационные данные.

## Запуск

1. [Перцептрон](part1_mlp/README.md) — `python -m part1_mlp.main`
2. [Подготовка изображений](part2_prepare/README.md) — `python -m part2_prepare.cli doctor` и `python -m part2_prepare.cli prepare`
3. [Параллельная обработка](part3_parallel/README.md) — `python -m part3_parallel.performance`

Результаты обработки сохраняются в data/output. Для всех частей достаточно CPU.
Время двух режимов можно сравнить с [примером замера](performance_report.json).
