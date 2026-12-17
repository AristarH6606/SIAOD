#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 2. Эксперимент: высота BST и деградация операций — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-02 (Cases) и правилами использования генеративного ИИ
(docs/ai-verification.md). Класс BST из ЛР 5 рекомендуется подключить как
модуль; ниже дан минимальный узел и сигнатуры на случай автономного запуска.

Запуск: python dz02-bst-height-starter.py --variant N
"""
from __future__ import annotations

import argparse
import random
import statistics
import time
import matplotlib.pyplot as plt
import math

# ---------------------------------------------------------------------------
# 1. Узел и итеративная вставка
#    Внимание: на упорядоченном потоке дерево вырождается в список глубиной
#    до 10^4, поэтому вставка и обходы должны быть итеративными —
#    рекурсивные варианты вызовут RecursionError.
# ---------------------------------------------------------------------------


class Node:
    """Узел BST: ключ и ссылки на левое и правое поддеревья."""

    __slots__ = ("key", "left", "right")

    def __init__(self, key: int) -> None:
        self.key = key
        self.left: Node | None = None
        self.right: Node | None = None


def insert_iter(root: Node | None, key: int) -> Node:
    if root is None:
        return Node(key)
    current = root
    while True:
        if key < current.key:
            if current.left is None:
                current.left = Node(key)
                return root
            current = current.left
        elif key > current.key:
            if current.right is None:
                current.right = Node(key)
                return root
            current = current.right
        else:
            return root  # дубликат — игнорируем


def build_bst(keys: list[int]) -> Node | None:
    """Строит BST последовательной итеративной вставкой ключей."""
    root: Node | None = None
    for key in keys:
        root = insert_iter(root, key)
    return root


# ---------------------------------------------------------------------------
# 2. Измеряемые величины: высота и средняя глубина узла
# ---------------------------------------------------------------------------


def tree_height(root: Node | None) -> int:
    if root is None:
        return -1
    max_depth = 0
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > max_depth:
            max_depth = depth
        if node.left:
            stack.append((node.left, depth + 1))
        if node.right:
            stack.append((node.right, depth + 1))
    return max_depth


def sum_depths(root: Node | None) -> int:
    if root is None:
        return 0
    total = 0
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        total += depth
        if node.left:
            stack.append((node.left, depth + 1))
        if node.right:
            stack.append((node.right, depth + 1))
    return total


def count_nodes(root: Node | None) -> int:
    if root is None:
        return 0
    count = 0
    stack = [root]
    while stack:
        node = stack.pop()
        count += 1
        if node.left:
            stack.append(node.left)
        if node.right:
            stack.append(node.right)
    return count


def avg_depth(root: Node | None) -> float:
    n = count_nodes(root)
    if n == 0:
        return 0.0
    return sum_depths(root) / n


def inorder_keys(root: Node | None) -> list[int]:
    result = []
    stack = []
    current = root
    while stack or current:
        while current:
            stack.append(current)
            current = current.left
        current = stack.pop()
        result.append(current.key)
        current = current.right
    return result


# ---------------------------------------------------------------------------
# 3. Верификация (шаги 1–3 методики docs/ai-verification.md)
# ---------------------------------------------------------------------------


def self_check() -> None:
    """Граничные деревья, аналитические значения, сверка с эталоном sorted()."""
    # Граничные случаи: пустое дерево и один узел
    assert tree_height(None) == -1
    assert avg_depth(None) == 0.0
    single = build_bst([42])
    assert tree_height(single) == 0
    assert count_nodes(single) == 1

    # Типовой случай: [2, 1, 3] — идеально сбалансированное дерево из 3 узлов
    small = build_bst([2, 1, 3])
    assert tree_height(small) == 1
    assert sum_depths(small) == 2  # 0 (корень) + 1 + 1

    # Вырожденный случай: упорядоченные ключи 1..n дают "список"
    n = 100
    degenerate = build_bst(list(range(1, n + 1)))
    assert tree_height(degenerate) == n - 1
    assert avg_depth(degenerate) == (n - 1) / 2  # (0+1+...+(n-1)) / n

    # Сверка с эталоном стандартной библиотеки: инвариант BST —
    # in-order-обход совпадает с sorted() на случайных наборах ключей
    rng = random.Random(0)
    for _ in range(200):
        keys = rng.sample(range(-1000, 1000), rng.randint(1, 60))
        root = build_bst(keys)
        assert inorder_keys(root) == sorted(keys)
        assert count_nodes(root) == len(keys)
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент и каркас замеров (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

SIZES = [100, 300, 1_000, 3_000, 10_000]  # геометрический шаг, n до 10^4
REPEATS = 5


def random_keys(n: int, rng: random.Random) -> list[int]:
    """n уникальных случайных ключей (детерминированно по seed варианта)."""
    return rng.sample(range(10 * n), n)


def ordered_keys(n: int) -> list[int]:
    """n упорядоченных ключей 1..n — худший поток вставок для BST."""
    return list(range(1, n + 1))


def bench_search(root: Node | None, queries: list[int]) -> float:
    """Медиана времени поиска всех ключей queries по REPEATS запускам."""

    def run() -> None:
        for q in queries:
            node = root
            while node is not None and node.key != q:
                node = node.left if q < node.key else node.right

    run()  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        run()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_experiment(seed: int) -> None:
    """Таблица: n, высота и средняя глубина для двух потоков, опорные величины + графики."""
    rng = random.Random(seed)
    header = (f"{'n':>7} {'h_случ':>8} {'d_случ':>8} "
              f"{'h_упор':>8} {'d_упор':>8} {'log2(n)':>8}")
    print(header)

    # Списки для графиков
    ns = []
    h_rand_list = []
    d_rand_list = []
    h_ord_list = []
    d_ord_list = []
    log2_list = []

    for n in SIZES:
        root_rand = build_bst(random_keys(n, rng))
        root_ord = build_bst(ordered_keys(n))

        h_rand = tree_height(root_rand)
        d_rand = avg_depth(root_rand)
        h_ord = tree_height(root_ord)
        d_ord = avg_depth(root_ord)
        log2_n = math.log2(n)

        print(f"{n:>7} {h_rand:>8} "
              f"{d_rand:>8.1f} {h_ord:>8} "
              f"{d_ord:>8.1f} {log2_n:>8.1f}")

        # Замер времени поиска
        queries = random_keys(n, rng)
        t_rand = bench_search(root_rand, queries)
        t_ord = bench_search(root_ord, queries)
        print(f"        t_поиск_случ={t_rand:.6f} c, t_поиск_упор={t_ord:.6f} c")

        # Сохраняем для графиков
        ns.append(n)
        h_rand_list.append(h_rand)
        d_rand_list.append(d_rand)
        h_ord_list.append(h_ord)
        d_ord_list.append(d_ord)
        log2_list.append(log2_n)

    # === ПОСТРОЕНИЕ ГРАФИКОВ ===
    print("\nПостроение графиков...")

    # График 1: Высота дерева
    plt.figure(figsize=(8, 5))
    plt.plot(ns, h_rand_list, marker='o', label='BST (случайные ключи)')
    plt.plot(ns, h_ord_list, marker='s', label='BST (упорядоченные ключи)')
    plt.plot(ns, log2_list, marker='^', linestyle='--', label='log₂(n) (теория)')
    plt.plot(ns, ns, linestyle=':', color='gray', label='n (линейная деградация)')
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Размер дерева n (log)')
    plt.ylabel('Высота дерева (log)')
    plt.title('Высота BST: случайный vs упорядоченный поток')
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.7)
    plt.savefig('graph_dz02_height.png', dpi=150)
    plt.close()

    # График 2: Средняя глубина узла
    plt.figure(figsize=(8, 5))
    plt.plot(ns, d_rand_list, marker='o', label='BST (случайные ключи)')
    plt.plot(ns, d_ord_list, marker='s', label='BST (упорядоченные ключи)')
    plt.plot(ns, log2_list, marker='^', linestyle='--', label='log₂(n) (теория)')
    plt.plot(ns, [n / 2 for n in ns], linestyle=':', color='gray', label='n/2 (деградация)')
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Размер дерева n (log)')
    plt.ylabel('Средняя глубина узла (log)')
    plt.title('Средняя глубина BST: случайный vs упорядоченный поток')
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.7)
    plt.savefig('graph_dz02_avg_depth.png', dpi=150)
    plt.close()

    print("Сохранены графики: graph_dz02_height.png, graph_dz02_avg_depth.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    run_experiment(seed)


if __name__ == "__main__":
    main()
