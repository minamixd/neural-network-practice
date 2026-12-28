# Подготовка RGB-изображений
Из корня проекта выполните команды

    python -m part2_prepare.cli doctor
    python -m part2_prepare.cli prepare --path data/input --ext png jpg --size 64 --output data/output/all.npy

Значения из .env.example можно установить в окружении оболочки.
Файл автоматически не загружается. CLI имеет приоритет над ENV.
--log-level меняет уровень сообщений. Допустимы PNG, JPEG, BMP, WebP.
Выход содержит N × сторона × сторона × 3 значений float32 от 0 до 1
в лексикографическом порядке путей. Метки не добавляются.
Проверка GPU по nvidia-smi относится к драйверу, установка CUDA не нужна.
