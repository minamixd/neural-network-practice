"""Полносвязная сеть для бинарной классификации."""
from zipfile import BadZipFile

import numpy as np

from .exceptions import (InputError, InvalidLayerSizeError,
                         MismatchedDataError, StorageError)


def sigmoid(values):
    """Вернуть устойчивую логистическую функцию для массива values."""
    return np.exp(-np.logaddexp(0, -values))


class NeuralNetwork:
    """Один скрытый слой, один бинарный выход, оптимизация по мини-батчам."""

    def __init__(self, inputs, hidden, activation='relu', outputs=1):
        """Задать размеры слоёв и название скрытой активации."""
        if min(inputs, hidden) < 1 or outputs != 1 or inputs * hidden > 10**7:
            raise InvalidLayerSizeError('Проверьте размеры. Нужен один выход.')
        if activation not in ('relu', 'sigmoid'):
            raise InputError('Выберите relu или sigmoid')
        self.activation = activation
        self.rng = np.random.default_rng(42)
        self.w1 = self.rng.normal(0, (2 / inputs)**0.5, (inputs, hidden))
        self.w2 = self.rng.normal(0, hidden**-0.5, (hidden, 1))
        self.b1 = np.zeros(hidden)
        self.b2 = np.zeros(1)
        self.mean = np.zeros(inputs)
        self.scale = np.ones(inputs)
        self.history = []

    def forward(self, features):
        """Вернуть вероятности для матрицы исходных признаков features."""
        if (features.ndim != 2 or features.shape[1] != len(self.mean)
                or not np.isfinite(features).all()):
            raise MismatchedDataError(f'Ожидается признаков: {len(self.mean)}')
        self.normal = (features - self.mean) / self.scale
        linear = self.normal @ self.w1 + self.b1
        self.hidden = (np.maximum(0, linear) if self.activation == 'relu'
                       else sigmoid(linear))
        self.logits = self.hidden @ self.w2 + self.b2
        return sigmoid(self.logits)

    def backward(self, predicted, targets, rate):
        """Обновить параметры по прогнозу, меткам и шагу rate. Возврата нет."""
        delta = (predicted - targets) / len(targets)
        slope = (self.hidden > 0 if self.activation == 'relu'
                 else self.hidden * (1 - self.hidden))
        inner = (delta @ self.w2.T) * slope
        self.w2 -= rate * self.hidden.T @ delta
        self.b2 -= rate * delta.sum(axis=0)
        self.w1 -= rate * self.normal.T @ inner
        self.b1 -= rate * inner.sum(axis=0)

    def fit(self, dataset, rate, epochs, batch):
        """Обучить на dataset с заданным шагом, числом эпох и размером батча.

        Возвращает итоговую точность на отложенной выборке.
        """
        if not 0 < rate <= 10 or min(epochs, batch) < 1:
            raise InputError('Нужны шаг (0, 10], эпохи и батч от 1')
        if len(dataset.mean) != len(self.mean):
            raise MismatchedDataError('Размер входа не совпадает с CSV')
        self.mean, self.scale = dataset.mean, dataset.scale
        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(len(dataset.train))
            for start in range(0, len(order), batch):
                rows = dataset.train[order[start:start + batch]]
                self.backward(self.forward(rows[:, :-1]), rows[:, -1:], rate)
            self.forward(dataset.train[:, :-1])
            loss = (np.logaddexp(0, self.logits)
                    - dataset.train[:, -1:] * self.logits).mean()
            self.history.append(float(loss))
            if epoch == 1 or epoch % max(1, epochs // 4) == 0 or epoch == epochs:
                print(f'Эпоха {epoch:3}   BCE = {loss:.6f}')
        predicted = self.forward(dataset.test[:, :-1]) >= 0.5
        return np.mean(predicted == dataset.test[:, -1:])

    def save(self, path):
        """Записать веса, шкалы и историю по пути path. Возврата нет."""
        try:
            with open(path, 'wb') as stream:
                np.savez(stream, activation=self.activation, history=self.history,
                         mean=self.mean, scale=self.scale, w1=self.w1,
                         w2=self.w2, b1=self.b1, b2=self.b2)
        except OSError as error:
            raise StorageError(str(error)) from error

    @classmethod
    def load(cls, path):
        """Вернуть проверенную сеть из архива path без загрузки pickle."""
        try:
            archive = np.load(path, allow_pickle=False)
            if isinstance(archive, np.ndarray):
                raise ValueError
            with archive as saved:
                inputs, hidden = saved['w1'].shape
                net = cls(inputs, hidden, str(saved['activation']))
                for key in ('w1', 'w2', 'b1', 'b2', 'mean', 'scale'):
                    value = saved[key].astype(float)
                    if (value.shape != getattr(net, key).shape
                            or not np.isfinite(value).all()):
                        raise ValueError
                    setattr(net, key, value)
                history = saved['history'].astype(float)
                if (history.ndim != 1 or not np.isfinite(history).all()
                        or np.any(net.scale <= 0)):
                    raise ValueError
                net.history = history.tolist()
                return net
        except (OSError, KeyError, ValueError, EOFError, BadZipFile,
                TypeError) as error:
            raise StorageError(f'Не удалось загрузить веса из {path}') from error
