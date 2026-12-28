"""Чтение числовых данных и разбиение выборки."""
import numpy as np

from .exceptions import InputError, MismatchedDataError, StorageError


def read_csv(path):
    """Вернуть числовую матрицу из CSV с заголовком по пути path."""
    try:
        with open(path, encoding='utf-8-sig') as stream:
            width = len(stream.readline().strip().split(','))
            matrix = np.loadtxt(stream, delimiter=',', ndmin=2)
    except OSError as error:
        raise StorageError(str(error)) from error
    except ValueError as error:
        raise MismatchedDataError('Проверьте числа и разделитель CSV') from error
    if (not matrix.size or matrix.shape[1] != width
            or not np.isfinite(matrix).all()):
        raise MismatchedDataError('Пустая таблица, NaN или неверный заголовок')
    return matrix


class DatasetManager:
    """Загружает CSV и вычисляет статистики только на обучающих строках."""

    def __init__(self, path, fraction=0.8):
        """Разделить CSV path, выделив долю fraction на обучение."""
        data = read_csv(path)
        split = int(len(data) * fraction)
        if not 0 < split < len(data):
            raise InputError('Нужны непустые train и test')
        if data.shape[1] < 2 or not np.isin(data[:, -1], [0, 1]).all():
            raise MismatchedDataError('Нужны признаки и последний столбец 0/1')
        np.random.default_rng(7).shuffle(data)
        self.train, self.test = data[:split], data[split:]
        features = self.train[:, :-1]
        self.mean = features.mean(axis=0)
        deviation = features.std(axis=0)
        self.scale = np.where(deviation == 0, 1, deviation)
