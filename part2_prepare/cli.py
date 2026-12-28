"""Проверка окружения и создание массива изображений."""
import argparse
import logging
import os
import platform
import shutil
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter


def doctor():
    """Вывести сведения об окружении без параметров и результата."""
    print('Python', platform.python_version())
    print('Каталог', Path.cwd())
    for package in ('numpy', 'Pillow', 'matplotlib'):
        try:
            print(package, version(package))
        except PackageNotFoundError:
            print(package, 'не установлен')
    executable = shutil.which('nvidia-smi')
    if not executable:
        print('CUDA: nvidia-smi не найден, GPU не подтверждён')
        return
    try:
        result = subprocess.run([executable], capture_output=True,
                                text=True, timeout=8, check=True)
        print('Данные драйвера NVIDIA', result.stdout)
    except (OSError, subprocess.SubprocessError) as error:
        print('Ошибка диагностики GPU', error)


def main():
    """Разобрать параметры командной строки и выполнить выбранную операцию."""
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True, dest='command')
    commands.add_parser('doctor')
    build = commands.add_parser('prepare')
    build.add_argument('--path', default=os.getenv('DATA_PATH', 'data/input'))
    build.add_argument('--ext', nargs='+', default=['png', 'jpg', 'jpeg'])
    target = Path(os.getenv('OUTPUT_DIR', 'data/output')) / 'images.npy'
    build.add_argument('--output', type=Path, default=target)
    build.add_argument('--size', type=int, default=64)
    build.add_argument('--log-level', default=os.getenv('LOG_LEVEL', 'INFO'))
    args = parser.parse_args()
    if args.command == 'doctor':
        doctor()
        return
    try:
        from .scanner import prepare
        logging.basicConfig(level=args.log_level.upper(), format='%(message)s')
        extensions = {'.' + item.lower().lstrip('.') for group in args.ext
                      for item in group.split(',')}
        if (not 0 < args.size <= 4096 or args.output.suffix != '.npy'
                or not extensions <= {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}):
            parser.error('Проверьте расширения, выход .npy и размер 1..4096')
        start = perf_counter()
        shape, volume = prepare(args.path, extensions, args.output, args.size)
        logging.info('Записан %s', args.output)
        print(f'Файлов {shape[0]}, форма {shape}, float32, {volume} байт')
        print(f'Время {perf_counter() - start:.4f} с')
    except (ImportError, OSError, ValueError, MemoryError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
