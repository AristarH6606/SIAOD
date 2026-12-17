#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 8. Хеш-таблица с отдельным цепочечным хешированием — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-08 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Запуск: python lab08-hash-table-starter.py --variant N
"""
from __future__ import annotations

import argparse
import random
import statistics
import string
import time
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Хеш-функции для строковых ключей
# ---------------------------------------------------------------------------

P = 31  # основание полинома (простое число, близкое к размеру алфавита)


def poly_hash(key: str, mod: int) -> int:
    h = 0
    for char in key:
        h = (h * P + ord(char)) % mod
    return h


def bad_hash(key: str, mod: int) -> int:
    return (ord(key[0]) if key else 0) % mod


# ---------------------------------------------------------------------------
# 2. Хеш-таблица с отдельными цепочками
# ---------------------------------------------------------------------------


class HashTable:

    INITIAL_CAPACITY = 8

    def __init__(self, capacity: int = INITIAL_CAPACITY, hash_fn=poly_hash,
                 max_load_factor: float = 0.75) -> None:
        self._buckets: list[list[tuple[str, object]]] = [[] for _ in range(capacity)]
        self._size = 0
        self._hash_fn = hash_fn
        # max_load_factor=float("inf") отключает rehash — нужно в эксперименте,
        # где коэффициент загрузки задаётся вручную
        self._max_load_factor = max_load_factor

    def _bucket_index(self, key: str) -> int:
        return self._hash_fn(key, len(self._buckets))

    @property
    def load_factor(self) -> float:
        return self._size / len(self._buckets)

    def put(self, key: str, value: object) -> None:
        idx = self._bucket_index(key)
        bucket = self._buckets[idx]


        for i, (k, v) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return


        bucket.append((key, value))
        self._size += 1


        if self.load_factor > self._max_load_factor:
            self._rehash()

    def get(self, key: str, default: object = None) -> object:
        idx = self._bucket_index(key)
        for k, v in self._buckets[idx]:
            if k == key:
                return v
        return default

    def delete(self, key: str) -> None:
        idx = self._bucket_index(key)
        bucket = self._buckets[idx]
        for i, (k, v) in enumerate(bucket):
            if k == key:
                del bucket[i]
                self._size -= 1
                return
        raise KeyError(f"Ключ {key!r} не найден")

    def __len__(self) -> int:
        return self._size

    def _rehash(self) -> None:
        old_buckets = self._buckets
        new_capacity = len(old_buckets) * 2
        self._buckets = [[] for _ in range(new_capacity)]
        self._size = 0

        for bucket in old_buckets:
            for key, value in bucket:
                self.put(key, value)  # put сам вызовет _rehash, если нужно, но сейчас α < 0.75

    def chain_lengths(self) -> list[int]:
        return [len(bucket) for bucket in self._buckets]


# ---------------------------------------------------------------------------
# 3. Верификация: инварианты, граничные случаи, сверка с dict
# ---------------------------------------------------------------------------


def check_invariants(table: HashTable) -> None:
    n_buckets = len(table._buckets)
    seen: set[str] = set()
    for i, bucket in enumerate(table._buckets):
        for key, _value in bucket:
            assert table._hash_fn(key, n_buckets) == i, \
                f"ключ {key!r} лежит не в своём бакете"
            assert key not in seen, f"ключ {key!r} встречается дважды"
            seen.add(key)
    assert sum(table.chain_lengths()) == len(table), \
        "сумма длин цепочек не равна размеру таблицы"


def random_keys(rng: random.Random, n: int, length: int = 8) -> list[str]:
    """n различных случайных строковых ключей фиксированной длины."""
    keys: set[str] = set()
    while len(keys) < n:
        keys.add("".join(rng.choice(string.ascii_lowercase) for _ in range(length)))
    return list(keys)


def self_check() -> None:
    """Граничные и типовые случаи + сверка поведения с эталоном dict."""
    t = HashTable()
    assert len(t) == 0
    assert t.get("нет") is None  # отсутствующий ключ -> default
    t.put("a", 1)
    t.put("a", 2)  # обновление значения, а не дубликат
    assert len(t) == 1 and t.get("a") == 2
    t.delete("a")
    assert len(t) == 0
    try:
        t.delete("a")
        raise AssertionError("delete отсутствующего ключа обязан дать KeyError")
    except KeyError:
        pass

    # rehash: после массовой вставки α не превышает порога, ключи не теряются
    t = HashTable()
    rng = random.Random(0)
    for key in random_keys(rng, 100):
        t.put(key, 0)
    assert len(t) == 100 and t.load_factor <= t._max_load_factor
    check_invariants(t)

    # сверка с dict на последовательности случайных операций
    t, etalon = HashTable(), {}
    keys = random_keys(rng, 40)
    for _ in range(2000):
        key, op = rng.choice(keys), rng.random()
        if op < 0.5:
            value = rng.randint(0, 999)
            t.put(key, value)
            etalon[key] = value
        elif op < 0.8:
            assert t.get(key, -1) == etalon.get(key, -1)
        elif key in etalon:
            t.delete(key)
            del etalon[key]
        assert len(t) == len(etalon)
    check_invariants(t)
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент: гистограмма длин цепочек для двух хеш-функций
# ---------------------------------------------------------------------------


def chain_length_experiment(seed: int, n_keys: int = 2000, capacity: int = 512) -> None:
    """Распределение длин цепочек: poly_hash против bad_hash на одном наборе ключей."""
    rng = random.Random(seed)
    keys = random_keys(rng, n_keys)

    print("\nЭксперимент с длинами цепочек:")
    for name, fn in [("poly_hash", poly_hash), ("bad_hash", bad_hash)]:
        # ёмкость фиксирована (rehash отключён), чтобы гистограммы были сравнимы
        table = HashTable(capacity=capacity, hash_fn=fn, max_load_factor=float("inf"))
        for key in keys:
            table.put(key, 0)
        check_invariants(table)
        lengths = table.chain_lengths()

        max_chain = max(lengths)
        empty_count = lengths.count(0)
        avg_chain = sum(lengths) / len(lengths)

        print(f"\n  {name}:")
        print(f"    макс. длина цепочки = {max_chain}")
        print(f"    пустых бакетов = {empty_count} из {capacity}")
        print(f"    средняя длина = {avg_chain:.2f}")
        print(f"    распределение длин: { {l: lengths.count(l) for l in sorted(set(lengths))} }")

        # --- ПОСТРОЕНИЕ ГИСТОГРАММЫ ---
        plt.figure(figsize=(8, 5))

        # Гистограмма: по оси X — длина цепочки, по оси Y — сколько таких бакетов
        bins = range(0, max_chain + 2)
        plt.hist(lengths, bins=bins, align='left', rwidth=0.8,
                 color='skyblue' if name == "poly_hash" else 'salmon',
                 edgecolor='black', alpha=0.7)

        plt.xlabel('Длина цепочки')
        plt.ylabel('Число бакетов')
        plt.title(f'Гистограмма длин цепочек: {name} (n={n_keys}, capacity={capacity})')
        plt.xticks(range(0, max_chain + 1))
        plt.grid(axis='y', ls="--", alpha=0.7)

        # Добавляем среднюю линию для наглядности
        plt.axvline(avg_chain, color='red', linestyle='--', label=f'Средняя = {avg_chain:.2f}')
        plt.legend()

        filename = f'histogram_lab8_{name}.png'
        plt.savefig(filename, dpi=150)
        plt.close()
        print(f"    Сохранена гистограмма: {filename}")

    print("\nЭксперимент завершён.")


# ---------------------------------------------------------------------------
# 5. Бенчмарк: среднее время операций от α (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

ALPHAS = [0.1, 0.25, 0.5, 0.75, 1.0, 2.0]
CAPACITY = 4096  # фиксированная ёмкость: α регулируется числом ключей
N_PROBES = 1000  # число операций get в одном замере
REPEATS = 5


def bench(fn) -> float:
    """Медиана времени выполнения fn() по REPEATS запускам, с прогревом."""
    fn()  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int) -> None:
    """Среднее время get при разных α + сравнение со встроенным dict."""
    rng = random.Random(seed)

    # Списки для сбора данных под график
    alphas_plot = []
    times_table = []
    times_dict = []

    print("\nсреднее время get, мкс/операция:")
    for alpha in ALPHAS:
        n = int(CAPACITY * alpha)
        keys = random_keys(rng, n)
        table = HashTable(capacity=CAPACITY, max_load_factor=float("inf"))
        etalon = {}
        for key in keys:
            table.put(key, 0)
            etalon[key] = 0
        probes = [rng.choice(keys) for _ in range(N_PROBES)]

        def probe_table() -> None:
            for key in probes:
                table.get(key)

        def probe_dict() -> None:
            for key in probes:
                etalon.get(key)

        t_table = bench(probe_table) / N_PROBES * 1e6
        t_dict = bench(probe_dict) / N_PROBES * 1e6

        # Сохраняем для графика
        alphas_plot.append(alpha)
        times_table.append(t_table)
        times_dict.append(t_dict)

        print(f"  α={alpha:>4}  HashTable={t_table:8.3f}  dict={t_dict:8.3f}")

    # --- ПОСТРОЕНИЕ ГРАФИКА ---
    print("\nПостроение графика время от α...")

    plt.figure(figsize=(8, 5))
    plt.plot(alphas_plot, times_table, marker='o', label='HashTable (poly_hash)', color='blue')
    plt.plot(alphas_plot, times_dict, marker='s', label='dict (эталон)', color='green')

    plt.xlabel('Коэффициент загрузки α')
    plt.ylabel('Среднее время get (мкс)')
    plt.title('Зависимость времени get от коэффициента загрузки')
    plt.legend()
    plt.grid(True, ls="--", alpha=0.7)

    plt.savefig('graph_lab8_time_alpha.png', dpi=150)
    plt.close()
    print("Сохранён график: graph_lab8_time_alpha.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    chain_length_experiment(seed)
    run_benchmarks(seed)


if __name__ == "__main__":
    main()
