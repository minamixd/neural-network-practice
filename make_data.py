"""Создание воспроизводимых учебных данных."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def generate(root):
    """Создать в каталоге root CSV и изображения, ничего не возвращать."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    random = np.random.default_rng(42)
    points = random.uniform(-2, 2, (600, 2))
    labels = (points[:, 0] * points[:, 1] < 0).astype(int)
    np.savetxt(root / 'signs.csv', np.c_[points, labels], delimiter=',',
               header='horizontal,vertical,opposite', comments='',
               fmt=['%.6f', '%.6f', '%d'])
    for index in range(48):
        folder = root / ('circle' if index % 2 else 'square')
        folder.mkdir(exist_ok=True)
        picture = Image.new('RGB', (128, 128), 'navy')
        draw = ImageDraw.Draw(picture)
        paint = draw.ellipse if index % 2 else draw.rectangle
        left, top = random.integers(5, 50, 2)
        paint((left, top, left + 68, top + 68), fill='orange')
        suffix = 'png' if index % 4 < 2 else 'jpg'
        picture.save(folder / f'{index:02}.{suffix}')


if __name__ == '__main__':
    generate('data/input')
