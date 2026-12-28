"""Чтение в потоках, преобразования в отдельных процессах."""
import logging
from multiprocessing import get_context
from queue import Queue
from threading import Lock, Semaphore, Thread

from part2_prepare.scanner import read_image, scan
from .augment import augment

FORMATS = {'.png', '.jpg', '.jpeg'}


def sequential(root, size):
    """Прочитать дерево root, вернуть словарь троек со стороной size."""
    return dict(augment(index, read_image(path, size))
                for index, path in enumerate(scan(root, FORMATS)))


def parallel(root, size, readers, workers):
    """Вернуть тройки из root, используя readers потоков и workers процессов."""
    paths = Queue(maxsize=8)
    images = Queue(maxsize=8)
    lock = Lock()
    slots = Semaphore(2 * workers)
    errors = Queue()
    result = {}
    count = 0

    def produce():
        """Перечислить пути и отправить сигнал каждому читателю."""
        try:
            for item in enumerate(scan(root, FORMATS)):
                paths.put(item)
        except OSError as error:
            errors.put(error)
        finally:
            logging.info('Обход завершён')
            for _ in range(readers):
                paths.put(None)

    def consume():
        """Читать до сигнала завершения и учитывать успешные файлы."""
        nonlocal count
        try:
            while True:
                entry = paths.get()
                if entry is None:
                    break
                index, path = entry
                try:
                    image = read_image(path, size)
                except (OSError, ValueError, MemoryError) as error:
                    errors.put(error)
                    continue
                images.put((index, image))
                with lock:
                    count += 1
                    if count <= readers or count % 12 == 0:
                        logging.info('Прочитано %d, файл %s', count, path.name)
        finally:
            images.put(None)

    def collect(item):
        """Сохранить результат в родителе и освободить место в пуле."""
        index, triple = item
        result[index] = triple
        slots.release()

    def fail(error):
        """Передать исключение исполнителя в основную нить."""
        errors.put(error)
        slots.release()

    threads = [Thread(target=consume, name=f'Чтение-{i + 1}')
               for i in range(readers)]
    threads.append(Thread(target=produce, name='Поиск'))
    pool = get_context('spawn').Pool(workers)
    try:
        for thread in threads:
            thread.start()
        finished = 0
        while finished < readers:
            entry = images.get()
            if entry is None:
                finished += 1
            else:
                slots.acquire()
                pool.apply_async(augment, entry, callback=collect,
                                 error_callback=fail)
        for thread in threads:
            thread.join()
        pool.close()
    except BaseException:
        pool.terminate()
        raise
    finally:
        pool.join()
    if not errors.empty():
        raise errors.get()
    if count != len(result):
        raise RuntimeError('Получены не все результаты')
    logging.info('Завершены потоки и процессы, файлов %d', count)
    return result
