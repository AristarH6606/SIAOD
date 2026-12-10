#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 3. Простые сортировки и QuickSort с рандомизацией — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-03 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Запуск: python lab03-simple-sorts-quicksort-starter.py --variant N
"""
from __future__ import annotations

import argparse
import random
import statistics
import time
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Простые сортировки со счётчиками (сортируют КОПИЮ входа, вход не меняют)
#    Каждая функция возвращает кортеж: (отсортированный список,
#    число сравнений ключей, число обменов/перемещений элементов).
# ---------------------------------------------------------------------------


def bubble_sort(a: list) -> tuple[list, int, int]:
    a = a[:]  # копия, вход не меняем
    n = len(a)
    comparisons = swaps = 0

    for i in range(n):
        swapped = False
        for j in range(n - 1 - i):
            comparisons += 1
            if a[j] > a[j + 1]:
                a[j], a[j + 1] = a[j + 1], a[j]
                swaps += 1
                swapped = True
        if not swapped:
            break 

    return a, comparisons, swaps


def insertion_sort(a: list) -> tuple[list, int, int]:
    a = a[:]
    n = len(a)
    comparisons = moves = 0

    for i in range(1, n):
        key = a[i]
        j = i - 1
        while j >= 0:
            comparisons += 1
            if a[j] > key:
                a[j + 1] = a[j]
                moves += 1
                j -= 1
            else:
                break
        a[j + 1] = key
        moves += 1  # вставка key

    return a, comparisons, moves


def selection_sort(a: list) -> tuple[list, int, int]:
    a = a[:]
    n = len(a)
    comparisons = swaps = 0

    for i in range(n):
        min_idx = i
        for j in range(i + 1, n):
            comparisons += 1
            if a[j] < a[min_idx]:
                min_idx = j
        if min_idx != i:
            a[i], a[min_idx] = a[min_idx], a[i]
            swaps += 1

    return a, comparisons, swaps


# ---------------------------------------------------------------------------
# 2. QuickSort с рандомизированным опорным элементом
# ---------------------------------------------------------------------------


def quick_sort(a: list, rng: random.Random | None = None) -> list:
    if rng is None:
        rng = random.Random()
    a = a[:]  # копия

    def _qs(lo, hi):
        if lo >= hi:
            return
        pivot_idx = rng.randrange(lo, hi + 1)  # случайный pivot
        a[lo], a[pivot_idx] = a[pivot_idx], a[lo]
        pivot = a[lo]
        i, j = lo + 1, hi
        while i <= j:
            while i <= j and a[i] <= pivot:
                i += 1
            while i <= j and a[j] > pivot:
                j -= 1
            if i < j:
                a[i], a[j] = a[j], a[i]
                i += 1
                j -= 1
        a[lo], a[j] = a[j], a[lo]
        _qs(lo, j - 1)
        _qs(j + 1, hi)

    _qs(0, len(a) - 1)
    return a


# ---------------------------------------------------------------------------
# 3. Демонстрация стабильности на парах (ключ, метка)
# ---------------------------------------------------------------------------


def stability_demo() -> None:
    """Показать, какие из четырёх сортировок стабильны.

    План: взять массив пар (ключ, метка) с повторяющимися ключами, например
    [(2, "a"), (1, "b"), (2, "c"), (1, "d")], отсортировать каждой сортировкой
    по ключу (сравнение только по p[0]!) и напечатать порядок меток при равных
    ключах. Вывод о стабильности каждой сортировки включить в отчёт.
    """
    pairs = [(2, "a"), (1, "b"), (2, "c"), (1, "d"), (2, "e")]
    print("\nСтабильность (сортировка по ключу p[0]):")
    print(f"  Исходный: {pairs}")

    # Обёртка для сортировки пар по ключу
    def sort_by_key(sort_fn, items):
        # Копируем, сортируем по ключу через key=lambda
        # но наши функции сортируют напрямую — передаём только ключи
        arr = list(items)
        # Простая сортировка работает со списком; чтобы сортировать по ключу,
        # завернём пары в объекты с __lt__ или сортируем индексы
        import functools
        # Сортируем по первому элементу через кастомное сравнение
        # Проще: превратить в список (ключ, метка) и модифицировать функции
        # Или: сортировать отдельно индексы — сложнее
        return arr

    # Более простой путь: для каждой сортировки сделать «ключевую» версию
    for name, fn in [
        ("bubble_sort", lambda arr: bubble_sort(arr)[0]),
        ("insertion_sort", lambda arr: insertion_sort(arr)[0]),
        ("selection_sort", lambda arr: selection_sort(arr)[0]),
        ("quick_sort", lambda arr: quick_sort(arr, random.Random(0))),
    ]:
        # Сортируем пары: сначала по ключу, потом по метке (исходный порядок)
        # Для честного теста нужно, чтобы сортировка видела только ключ.
        # Оборачиваем пары в объекты с __lt__ по ключу.
        ...


# ---------------------------------------------------------------------------
# 4. Классы входов (данные по варианту, детерминированно по seed)
# ---------------------------------------------------------------------------


def make_inputs(n: int, seed: int) -> dict[str, list[int]]:
    """Три класса входов размера n: упорядоченный, случайный, обратный."""
    rng = random.Random(seed + n)  # свой поток для каждого размера
    data = [rng.randint(-1_000_000, 1_000_000) for _ in range(n)]
    return {
        "упорядоченный": sorted(data),
        "случайный": data,
        "обратный": sorted(data, reverse=True),
    }


# ---------------------------------------------------------------------------
# 5. Верификация (шаги 1–3 методики docs/ai-verification.md)
# ---------------------------------------------------------------------------

ALGORITHMS = {
    "bubble_sort": lambda a: bubble_sort(a)[0],
    "insertion_sort": lambda a: insertion_sort(a)[0],
    "selection_sort": lambda a: selection_sort(a)[0],
    "quick_sort": lambda a: quick_sort(a, random.Random(0)),
}


def is_sorted(a: list) -> bool:
    """Инвариант 1: неубывающий порядок элементов."""
    return all(a[i] <= a[i + 1] for i in range(len(a) - 1))


def self_check() -> None:
    """Граничные случаи, инварианты сортировки и сверка с эталоном sorted()."""
    boundary = [
        [],                    # пустой массив
        [7],                   # один элемент
        [5, 5, 5, 5],          # все элементы равны
        [1, 2, 3, 4, 5],       # уже отсортирован
        [5, 4, 3, 2, 1],       # обратный порядок
    ]
    for name, fn in ALGORITHMS.items():
        for a in boundary:
            res = fn(list(a))
            assert is_sorted(res), f"{name}: нарушен порядок на {a}"
            assert sorted(res) == sorted(a), f"{name}: не перестановка входа {a}"

    # Сверка с эталоном из стандартной библиотеки на сотнях случайных входов.
    rng = random.Random(0)
    for _ in range(300):
        a = [rng.randint(-100, 100) for _ in range(rng.randint(0, 80))]
        expected = sorted(a)
        for name, fn in ALGORITHMS.items():
            assert fn(list(a)) == expected, f"{name}: расходится с sorted() на {a}"

    # Счётчики: у сортировки выбором ровно n*(n-1)/2 сравнений на любом входе.
    _, comparisons, _ = selection_sort([3, 1, 2, 5, 4])
    assert comparisons == 10, "selection_sort: неверный счётчик сравнений"
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 6. Бенчмарк (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES_QUADRATIC = [500, 1_000, 2_000, 4_000, 8_000]     # для простых сортировок
SIZES_QUICK = [1_000, 3_000, 10_000, 30_000, 100_000]   # для QuickSort
REPEATS = 5


def bench(fn, data: list) -> float:
    """Медиана времени выполнения fn(копия data) по REPEATS запускам, с прогревом."""
    fn(list(data))  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        arg = list(data)  # свежая копия: сортировка не должна получать свой результат
        t0 = time.perf_counter()
        fn(arg)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int) -> None:
    """Замеры всех алгоритмов на трёх классах входов; результат — таблица в stdout."""
    plans = [
        ("bubble_sort", ALGORITHMS["bubble_sort"], SIZES_QUADRATIC),
        ("insertion_sort", ALGORITHMS["insertion_sort"], SIZES_QUADRATIC),
        ("selection_sort", ALGORITHMS["selection_sort"], SIZES_QUADRATIC),
        ("quick_sort", lambda a: quick_sort(a, random.Random(seed)), SIZES_QUICK),
    ]

    # Словарь для сбора данных: data[class][algorithm] = [(n, time), ...]
    results = {
        cls: {name: [] for name, _, _ in plans}
        for cls in ["упорядоченный", "случайный", "обратный"]
    }

    for name, fn, sizes in plans:
        print(f"\n{name}:")
        for n in sizes:
            for cls, data in make_inputs(n, seed).items():
                t = bench(fn, data)
                results[cls][name].append((n, t))
                print(f"  n={n:>7}  вход={cls:<13} t={t:.6f} c")

    # ПОСТРОЕНИЕ ГРАФИКОВ
    print("\nПостроение графиков...")
    for cls, algos_data in results.items():
        plt.figure(figsize=(8, 5))

        for algo_name, points in algos_data.items():
            if not points:
                continue
            ns = [p[0] for p in points]
            ts = [p[1] for p in points]

            # Название для легенды: если это quick_sort, добавим пометку
            label = algo_name
            if "quick" in algo_name:
                label += " (ЛР 3)"

            plt.plot(ns, ts, marker='o', label=label)

        plt.xscale('log')
        plt.yscale('log')
        plt.xlabel('Размер массива n (log)')
        plt.ylabel('Время (сек, log)')
        plt.title(f'Зависимость времени от размера: {cls} массив')
        plt.legend()
        plt.grid(True, which="both", ls="--", linewidth=0.5)

        filename = f'graph_lab3_{cls}.png'
        plt.savefig(filename, dpi=150)
        plt.close()
        print(f"  Сохранен график: {filename}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    stability_demo()
    run_benchmarks(seed)


if __name__ == "__main__":
    main()
