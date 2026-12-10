#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 6. Линейный, бинарный и интерполяционный поиск — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-06 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Каждая функция поиска работает с отсортированным по неубыванию массивом
и возвращает пару (индекс найденного элемента или -1, число сравнений ключей).

Запуск: python lab06-search-starter.py --variant N
"""
from __future__ import annotations

import argparse
import bisect
import random
import statistics
import time
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Алгоритмы поиска (реализуются вручную, без in/index/bisect в основной части)
# ---------------------------------------------------------------------------


def linear_search(a: list[int], key: int) -> tuple[int, int]:
    """Линейный поиск первого вхождения key.

    Возвращает (индекс первого вхождения или -1, число сравнений ключей).
    Ожидаемая сложность: TODO (обосновать в отчёте).
    """
    comparisons = 0
    for i in range(len(a)):
        comparisons += 1
        if a[i] == key:
            return i, comparisons
    return -1, comparisons


def binary_search(a: list[int], key: int) -> tuple[int, int]:
    """Бинарный поиск key в отсортированном массиве.

    Возвращает (индекс любого вхождения или -1, число сравнений ключей).
    Аккуратно поддерживайте инвариант обеих границ lo и hi: искомый элемент,
    если он есть, всегда лежит в текущем отрезке; цикл обязан завершаться.
    Ожидаемая сложность: TODO.
    """
    lo = 0
    hi = len(a) - 1
    comparisons = 0

    while lo <= hi:
        mid = (lo + hi) // 2
        comparisons += 1

        if a[mid] == key:
            return mid, comparisons
        elif a[mid] < key:
            lo = mid + 1
        else:
            hi = mid - 1

    return -1, comparisons


def interpolation_search(a: list[int], key: int) -> tuple[int, int]:
    """Интерполяционный поиск key в отсортированном массиве.

    Возвращает (индекс любого вхождения или -1, число сравнений ключей).
    Позиция зонда: mid = lo + (key - a[lo]) * (hi - lo) // (a[hi] - a[lo]).
    Обязательно защититься от деления на ноль при a[hi] == a[lo] и от выхода
    key за пределы [a[lo], a[hi]]. Средняя сложность на равномерных данных: TODO.
    """
    if not a:
        return -1, 0

    lo = 0
    hi = len(a) - 1
    comparisons = 0

    while lo <= hi and a[lo] <= key <= a[hi]:
        comparisons += 1

        # Защита от деления на ноль
        if a[hi] == a[lo]:
            if a[lo] == key:
                return lo, comparisons
            else:
                break

        # Формула интерполяции
        pos = lo + ((key - a[lo]) * (hi - lo)) // (a[hi] - a[lo])

        if a[pos] == key:
            return pos, comparisons
        elif a[pos] < key:
            lo = pos + 1
        else:
            hi = pos - 1

    # Если вышли из цикла, делаем последнее сравнение (чтобы счетчик не был 0)
    if lo <= hi:
        comparisons += 1
        if a[lo] == key:
            return lo, comparisons

    return -1, comparisons


# ---------------------------------------------------------------------------
# 2. Данные по варианту: два распределения, присутствующие/отсутствующие ключи
# ---------------------------------------------------------------------------


def make_dataset(n: int, distribution: str, rng: random.Random) -> list[int]:
    """Отсортированный массив n ключей: 'uniform' — равномерное распределение,
    'exponential' — неравномерное (экспоненциальное, значения сгущаются у нуля)."""
    if distribution == "uniform":
        return sorted(rng.randint(0, 10 * n) for _ in range(n))
    if distribution == "exponential":
        return sorted(int(rng.expovariate(1.0 / 1000.0)) for _ in range(n))
    raise ValueError(f"неизвестное распределение: {distribution!r}")


def pick_keys(a: list[int], rng: random.Random, count: int,
              present: bool) -> list[int]:
    """count ключей для серии поисков: присутствующие берутся из массива,
    отсутствующие подбираются вне множества его значений."""
    if present:
        return [a[rng.randrange(len(a))] for _ in range(count)]
    have = set(a)
    hi = (a[-1] if a else 0) + 2
    keys: list[int] = []
    while len(keys) < count:
        k = rng.randint(-hi, hi)
        if k not in have:
            keys.append(k)
    return keys


# ---------------------------------------------------------------------------
# 3. Репрезентативные тесты и инварианты (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------

ALGORITHMS = [
    ("linear", linear_search),
    ("binary", binary_search),
    ("interpolation", interpolation_search),
]


def self_check() -> None:
    """Граничные случаи + сверка с эталоном (оператор in, list.index, bisect)."""
    for name, fn in ALGORITHMS:
        # Пустой массив: элемент не найден, сравнений нет.
        assert fn([], 1) == (-1, 0), f"{name}: пустой массив"
        # Один элемент: найден / не найден.
        assert fn([7], 7)[0] == 0, f"{name}: один элемент, ключ найден"
        assert fn([7], 3)[0] == -1, f"{name}: один элемент, ключ отсутствует"
        # Первый, последний и отсутствующие ключи (внутри и вне диапазона).
        a = [1, 3, 3, 5, 8, 13, 21]
        assert fn(a, 1)[0] == 0, f"{name}: первый элемент"
        assert fn(a, 21)[0] == len(a) - 1, f"{name}: последний элемент"
        assert fn(a, 4)[0] == -1, f"{name}: отсутствующий ключ внутри диапазона"
        assert fn(a, 100)[0] == -1, f"{name}: ключ вне диапазона"

    # Сверка с эталоном стандартной библиотеки на случайных массивах.
    rng = random.Random(0)
    for _ in range(300):
        a = sorted(rng.randint(0, 60) for _ in range(rng.randint(1, 40)))
        key = rng.randint(-5, 65)
        # Эталон присутствия ключа — bisect_left (и, эквивалентно, оператор in).
        j = bisect.bisect_left(a, key)
        present = j < len(a) and a[j] == key
        assert present == (key in a)
        for name, fn in ALGORITHMS:
            idx, cmp_count = fn(a, key)
            assert cmp_count >= 1, f"{name}: счётчик сравнений не ведётся"
            if present:
                # При дубликатах бинарный/интерполяционный могут вернуть
                # любое вхождение — проверяем значение по индексу.
                assert idx != -1 and a[idx] == key, f"{name}: ключ не найден"
            else:
                assert idx == -1, f"{name}: найден отсутствующий ключ"
        # Линейный поиск обязан возвращать первое вхождение — эталон list.index.
        if present:
            assert linear_search(a, key)[0] == a.index(key)
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Бенчмарк: сравнения и время от n (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES = [1_000, 3_000, 10_000, 30_000, 100_000]
REPEATS = 5      # число повторов серии замеров (берётся медиана)
N_KEYS = 200     # число ключей в одной серии поисков


def bench(fn, a: list[int], keys: list[int]) -> float:
    """Медиана времени одной серии поисков по REPEATS запускам, с прогревом."""
    for k in keys:  # прогрев — не учитывается
        fn(a, k)
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for k in keys:
            fn(a, k)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def mean_comparisons(fn, a: list[int], keys: list[int]) -> float:
    """Среднее число сравнений ключей на один поиск."""
    return statistics.mean(fn(a, k)[1] for k in keys)


def run_benchmarks(seed: int) -> None:
    rng = random.Random(seed)

    # Списки для сбора данных под графики (для двух распределений)
    # Структура: {распределение: {алгоритм: {'n': [], 'comps': [], 'time': []}}}
    plot_data = {
        "uniform": {name: {'n': [], 'comps': [], 'time': []} for name, _ in ALGORITHMS},
        "exponential": {name: {'n': [], 'comps': [], 'time': []} for name, _ in ALGORITHMS}
    }

    # === ЧАСТЬ 1: ЗАМЕРЫ И ВЫВОД В КОНСОЛЬ ===
    for distribution in ("uniform", "exponential"):
        print(f"\nРаспределение: {distribution}")
        for n in SIZES:
            a = make_dataset(n, distribution, rng)
            for present in (True, False):
                keys = pick_keys(a, rng, N_KEYS, present)
                label = "есть" if present else "нет"
                for name, fn in ALGORITHMS:
                    # Линейный поиск на больших n занимает слишком много времени
                    if name == "linear" and n > 30_000:
                        continue

                    comps = mean_comparisons(fn, a, keys)
                    t = bench(fn, a, keys)

                    # Сохраняем данные для графиков (только для present=True, чтобы не дублировать)
                    if present:
                        plot_data[distribution][name]['n'].append(n)
                        plot_data[distribution][name]['comps'].append(comps)
                        plot_data[distribution][name]['time'].append(t)

                    print(f"  n={n:>7}  ключ {label:<4}  {name:<13}"
                          f"  сравнений={comps:>10.1f}"
                          f"  t={t:.6f} c")

    # === ЧАСТЬ 2: ПОСТРОЕНИЕ ГРАФИКОВ ===
    print("\nПостроение графиков...")
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не установлен — графики пропущены.")
        return

    for distribution in ("uniform", "exponential"):
        # --- График 1: Число сравнений от n ---
        plt.figure(figsize=(8, 5))
        for name, _ in ALGORITHMS:
            data = plot_data[distribution][name]
            if data['n']:  # Если есть данные (линейный может быть пропущен)
                plt.plot(data['n'], data['comps'], marker='o', label=f"{name} search")

        plt.xscale('log')
        plt.yscale('log')
        plt.xlabel('Размер массива n (log)')
        plt.ylabel('Среднее число сравнений (log)')
        plt.title(f'Сравнения при поиске: {distribution} (ключ есть)')
        plt.legend()
        plt.grid(True, which="both", ls="--", alpha=0.7)
        plt.savefig(f'graph_lab6_comps_{distribution}.png', dpi=150)
        plt.close()

        # --- График 2: Время от n ---
        plt.figure(figsize=(8, 5))
        for name, _ in ALGORITHMS:
            data = plot_data[distribution][name]
            if data['n']:
                plt.plot(data['n'], data['time'], marker='s', label=f"{name} search")

        plt.xscale('log')
        plt.yscale('log')
        plt.xlabel('Размер массива n (log)')
        plt.ylabel('Время серии поисков (сек, log)')
        plt.title(f'Время поиска: {distribution} (ключ есть)')
        plt.legend()
        plt.grid(True, which="both", ls="--", alpha=0.7)
        plt.savefig(f'graph_lab6_time_{distribution}.png', dpi=150)
        plt.close()

    print("Сохранены графики: graph_lab6_comps_uniform.png, graph_lab6_time_uniform.png,")
    print("                     graph_lab6_comps_exponential.png, graph_lab6_time_exponential.png")

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    run_benchmarks(seed)


if __name__ == "__main__":
    main()
