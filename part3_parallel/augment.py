"""Детерминированные преобразования для сравнения двух реализаций."""
import numpy as np


def augment(index, image):
    """По номеру и RGB-массиву вернуть номер и три версии изображения."""
    random = np.random.default_rng(index)
    turned = np.rot90(image, random.integers(1, 4))
    reflected = np.flip(turned, axis=1)
    noise = random.normal(0, 0.03, image.shape).astype('float32')
    return index, np.stack([image, reflected, np.clip(image + noise, 0, 1)])
