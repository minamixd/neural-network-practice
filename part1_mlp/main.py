"""Интерактивное меню. Запускается из корня проекта."""
from pathlib import Path

import numpy as np

from .exceptions import InputError, PracticeError, StorageError
from .manager import DatasetManager, read_csv
from .models import NeuralNetwork


def number(prompt, kind=int):
    """Запросить по подсказке prompt число указанного типа kind."""
    try:
        value = kind(input(prompt))
        if kind is float and not np.isfinite(value):
            raise ValueError
        return value
    except ValueError as error:
        raise InputError('Некорректное число') from error


def draw(history, path):
    """Записать график history по пути path без возвращаемого значения."""
    import matplotlib.pyplot as plt
    try:
        plt.plot(range(1, len(history) + 1), history)
        plt.xlabel('Эпоха')
        plt.ylabel('BCE')
        plt.savefig(path)
    except (OSError, ValueError) as error:
        raise StorageError(str(error)) from error
    finally:
        plt.close()


def main():
    """Вести диалог с пользователем до выхода. Без аргументов и результата."""
    net = data = None
    np.seterr(over='raise', invalid='raise', divide='raise')
    print('1 Создать   2 CSV   3 Обучить   4 Прогноз   5 Сохранить')
    print('6 Загрузить веса   7 График   8 Тестовый пример   0 Выход')
    while True:
        try:
            choice = number('Команда > ')
            if choice == 0:
                return
            if choice == 1:
                width = number('Число входов > ')
                hidden = number('Скрытых нейронов > ')
                output = number('Выходов (1) > ')
                name = input('Активация (relu/sigmoid) > ').strip().lower()
                net = NeuralNetwork(width, hidden, name, output)
                print(f'Создана сеть {width} → {hidden} → 1, {name}')
            elif choice == 2:
                path = input('Путь CSV > ')
                data = DatasetManager(path, number('Доля train > ', float))
                print(f'train = {len(data.train)}, test = {len(data.test)}')
            elif choice == 6:
                net = NeuralNetwork.load(input('Файл весов > '))
                print('Сеть восстановлена')
            elif choice not in (3, 4, 5, 7, 8):
                raise InputError('Нет такой команды')
            elif net is None:
                raise InputError('Сначала создайте или загрузите сеть')
            elif choice in (3, 8) and data is None:
                raise InputError('Сначала загрузите CSV')
            elif choice == 3:
                score = net.fit(data, number('Шаг > ', float),
                                number('Эпохи > '), number('Батч > '))
                print(f'Точность на тесте = {score:.2%}')
            elif choice == 4:
                path = input('CSV без цели или Enter для ручного ввода > ')
                if path:
                    features = read_csv(path)
                else:
                    try:
                        features = np.array([input('Признаки > ').split()],
                                            dtype=float)
                    except ValueError as error:
                        raise InputError('Введите числа через пробел') from error
                for prob in net.forward(features).flat:
                    print(f'P(1) = {prob:.6f}, класс {int(prob >= 0.5)}')
            elif choice == 5:
                net.save(input('Файл весов > '))
                print('Веса сохранены')
            elif choice == 7:
                if not net.history:
                    raise InputError('Нет истории обучения')
                draw(net.history, Path(input('Путь PNG > ')))
            else:
                row = data.test[0]
                prob = net.forward(row[None, :-1])[0, 0]
                print(f'Признаки {row[:-1]}, метка {int(row[-1])}')
                print(f'P(1) = {prob:.6f}, класс {int(prob >= 0.5)}')
        except PracticeError as error:
            print('Ошибка:', error)
        except (OverflowError, FloatingPointError, MemoryError) as error:
            print(InputError(f'Проверьте размер и масштаб данных: {error}'))
        except (EOFError, KeyboardInterrupt):
            return


if __name__ == '__main__':
    main()
