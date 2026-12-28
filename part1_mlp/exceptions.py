"""Ошибки, которые обрабатывает меню."""


class PracticeError(Exception):
    """Базовое исключение приложения."""


class InvalidLayerSizeError(PracticeError):
    """Недопустимая размерность слоя."""


class MismatchedDataError(PracticeError):
    """Некорректные данные или несовместимые формы."""


class InputError(PracticeError):
    """Ошибочный параметр пользователя."""


class StorageError(PracticeError):
    """Ошибка чтения либо записи файла."""
