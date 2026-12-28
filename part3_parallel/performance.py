"""Сравнение времени чтения и аугментации."""
import argparse
import json
import logging
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from .producer_consumer import parallel, sequential


def main():
    """Замерить оба режима и записать JSON и NPY по параметрам CLI."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', default=os.getenv('DATA_PATH', 'data/input'))
    parser.add_argument('--output', type=Path,
                        default=os.getenv('OUTPUT_DIR', 'data/output'))
    parser.add_argument('--size', type=int, default=64)
    parser.add_argument('--readers', type=int, default=3)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--log-level', default=os.getenv('LOG_LEVEL', 'INFO'))
    args = parser.parse_args()
    if not (1 <= args.readers <= 64 and 1 <= args.workers <= 64
            and 1 <= args.size <= 4096):
        parser.error('Размер 1..4096, потоки и процессы 1..64')
    try:
        logging.basicConfig(format='%(threadName)s | %(message)s',
                            level=args.log_level.upper())
        start = perf_counter()
        reference = sequential(args.path, args.size)
        elapsed = perf_counter() - start
        if not reference:
            parser.error('Нет изображений')
        start = perf_counter()
        actual = parallel(args.path, args.size, args.readers, args.workers)
        duration = perf_counter() - start
        same = reference.keys() == actual.keys() and all(
            np.array_equal(reference[key], actual[key]) for key in reference)
        if not same:
            raise ValueError('Массивы различаются')
        images = np.concatenate([actual[key] for key in sorted(actual)])
        report = dict(files=len(actual), shape=list(images.shape),
                      readers=args.readers, workers=args.workers,
                      sequential_s=round(elapsed, 6),
                      parallel_s=round(duration, 6),
                      speedup=round(elapsed / duration, 4), equal=same)
        args.output.mkdir(parents=True, exist_ok=True)
        np.save(args.output / 'augmented.npy', images)
        target = args.output / 'performance_report.json'
        target.write_text(json.dumps(report, indent=2), encoding='utf8')
        print(f'Последовательно {elapsed:.6f} с, параллельно {duration:.6f} с')
        print(f'Массивы совпали, форма {images.shape}')
        print(target)
    except (OSError, ValueError, RuntimeError, MemoryError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
