"""Общий обход дерева и подготовка изображений."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def scan(root, extensions):
    """Постепенно выдать пути из root с расширениями extensions."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f'Нет каталога {root}')
    for path in root.rglob('*'):
        if path.suffix.lower() in extensions and path.is_file():
            yield path


def read_image(path, size):
    """Вернуть квадратный RGB-массив float32 для файла path со стороной size."""
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert('RGB')
        resized = ImageOps.pad(rgb, (size, size))
        return np.asarray(resized, dtype=np.float32) / 255


def prepare(root, extensions, output, size):
    """Собрать изображения из root в output и вернуть форму и объём в байтах."""
    files = sorted(scan(root, extensions))
    if not files:
        raise ValueError('Подходящих файлов нет')
    output.parent.mkdir(parents=True, exist_ok=True)
    shape = (len(files), size, size, 3)
    temp = output.with_suffix('.npy.tmp')
    try:
        array = np.lib.format.open_memmap(temp, mode='w+', dtype='float32',
                                          shape=shape)
        try:
            for index, path in enumerate(files):
                array[index] = read_image(path, size)
            array.flush()
        finally:
            del array
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return shape, output.stat().st_size
