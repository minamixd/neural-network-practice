"""Проверки вычислений, ошибок и завершения задач."""
import multiprocessing
import tempfile
import unittest
from pathlib import Path

import numpy as np

from part1_mlp.exceptions import (InvalidLayerSizeError, MismatchedDataError,
                                  StorageError)
from part1_mlp.manager import DatasetManager, read_csv
from part1_mlp.models import NeuralNetwork
from part2_prepare.scanner import prepare
from part3_parallel.producer_consumer import parallel, sequential


class PracticeTests(unittest.TestCase):
    """Проверки на искусственных данных проекта."""

    def test_gradient(self):
        """Сопоставить градиенты скрытого слоя с центральной разностью."""
        features = np.array([[1., 2.], [-1., 0.5]])
        labels = np.array([[1], [0]])
        for name in ('relu', 'sigmoid'):
            net = NeuralNetwork(2, 5, name)
            base = net.w1.copy()
            step = 1e-6
            losses = []
            for shift in (step, -step):
                net.w1 = base + shift
                net.forward(features)
                losses.append((np.logaddexp(0, net.logits)
                               - labels * net.logits).mean())
            net.w1 = base.copy()
            net.backward(net.forward(features), labels, 1.)
            self.assertAlmostEqual((losses[0] - losses[1]) / (2 * step),
                                   (base - net.w1).sum(), places=6)

    def test_reload(self):
        """Проверить точность и совпадение предсказаний после загрузки."""
        data = DatasetManager('data/input/signs.csv')
        net = NeuralNetwork(2, 12)
        self.assertGreater(net.fit(data, .1, 80, 32), .95)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.npz'
            net.save(path)
            other = NeuralNetwork.load(path)
            features = data.test[:, :-1]
            np.testing.assert_array_equal(net.forward(features),
                                          other.forward(features))

    def test_errors(self):
        """Проверить обработку размера, пути и формы входа."""
        with self.assertRaises(InvalidLayerSizeError):
            NeuralNetwork(0, 2)
        with self.assertRaises(StorageError):
            read_csv('missing.csv')
        with self.assertRaises(MismatchedDataError):
            NeuralNetwork(2, 2).forward(np.ones((1, 3)))

    def test_prepare(self):
        """Проверить форму и диапазон пикселей."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'test.npy'
            prepare('data/input', {'.png'}, path, 32)
            images = np.load(path)
            self.assertEqual(images.shape, (24, 32, 32, 3))
            self.assertTrue(0 <= images.min() <= images.max() <= 1)

    def test_pool(self):
        """Сравнить данные после распараллеливания и проверить завершение."""
        reference = sequential('data/input', 16)
        actual = parallel('data/input', 16, 2, 2)
        self.assertEqual(reference.keys(), actual.keys())
        for key in reference:
            np.testing.assert_array_equal(reference[key], actual[key])
        self.assertFalse(multiprocessing.active_children())

    def test_broken(self):
        """Убедиться, что повреждённый файл не блокирует очереди."""
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'bad.png').write_bytes(b'broken')
            with self.assertRaises(OSError):
                parallel(folder, 16, 2, 2)
        self.assertFalse(multiprocessing.active_children())
