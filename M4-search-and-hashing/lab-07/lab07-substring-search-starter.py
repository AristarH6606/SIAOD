#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 7. Сравнительный анализ КМП, Рабина–Карпа и Бойера–Мура — стартовая заготовка.

Заготовка — это каркас, а не решение: заполните все TODO самостоятельно
в соответствии с КИМ-07 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Соглашения:
- каждая функция поиска возвращает пару (occurrences, comparisons):
  список ВСЕХ индексов вхождений шаблона (включая перекрывающиеся,
  по возрастанию) и число выполненных сравнений символов;
- пустой шаблон считаем не встречающимся: возвращаем ([], 0);
- таблицу плохого символа стройте словарём {символ: индекс}, а не списком
  на 256 позиций — тексты могут содержать произвольные символы Юникода.

Запуск: python lab07-substring-search-starter.py --variant N
"""
from __future__ import annotations

import argparse
import random
import statistics
import time
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Алгоритмы поиска подстрок (реализуются вручную, без re и str.find
#    в основной части; str.find используется только в эталоне для сверки)
# ---------------------------------------------------------------------------


def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Наивный поиск со сдвигом на одну позицию. Ожидаемая сложность: TODO.

    Эталон для сверки остальных алгоритмов: прост настолько, что в его
    корректности легко убедиться. Считайте каждое сравнение символов.
    """
    if not pattern:
        return [], 0

    n = len(text)
    m = len(pattern)
    occurrences = []
    comparisons = 0

    for i in range(n - m + 1):
        j = 0
        while j < m:
            comparisons += 1
            if text[i + j] != pattern[j]:
                break
            j += 1

        if j == m:
            occurrences.append(i)

    return occurrences, comparisons


def prefix_function(pattern: str) -> list[int]:
    """Префикс-функция шаблона: pi[i] — длина наибольшего собственного
    префикса подстроки pattern[:i+1], совпадающего с её суффиксом.

    Ожидаемая сложность построения: TODO (обосновать в отчёте).
    """
    m = len(pattern)
    pi = [0] * m
    j = 0

    for i in range(1, m):
        while j > 0 and pattern[i] != pattern[j]:
            j = pi[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
        pi[i] = j

    return pi


def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Кнута–Морриса–Пратта. Ожидаемая сложность: TODO.

    После найденного вхождения продолжайте по префикс-функции —
    перекрывающиеся вхождения не должны теряться.
    """
    if not pattern:
        return [], 0

    n = len(text)
    m = len(pattern)
    pi = prefix_function(pattern)
    occurrences = []
    comparisons = 0

    j = 0  # индекс в шаблоне
    for i in range(n):
        while j > 0 and text[i] != pattern[j]:
            comparisons += 1
            j = pi[j - 1]

        comparisons += 1
        if text[i] == pattern[j]:
            j += 1

        if j == m:
            occurrences.append(i - m + 1)
            j = pi[j - 1]  # Продолжаем поиск для перекрывающихся вхождений

    return occurrences, comparisons


def rabin_karp_search(text: str, pattern: str,
                      base: int = 256, mod: int = 1_000_000_007) -> tuple[list[int], int]:
    """Поиск Рабина–Карпа с полиномиальным хешем по модулю mod.

    Хеш окна пересчитывается за O(1) при сдвиге на один символ.
    При совпадении хешей ОБЯЗАТЕЛЬНА посимвольная проверка окна:
    равенство хешей не гарантирует равенства строк (коллизии).
    Ожидаемая сложность: TODO (средний и худший случаи).
    """
    if not pattern:
        return [], 0

    n = len(text)
    m = len(pattern)
    if m > n:
        return [], 0

    occurrences = []
    comparisons = 0

    # Вычисляем хеш шаблона и первого окна
    pattern_hash = 0
    window_hash = 0
    h = 1  # Множитель для старшего разряда (base^(m-1))

    for i in range(m - 1):
        h = (h * base) % mod

    for i in range(m):
        pattern_hash = (base * pattern_hash + ord(pattern[i])) % mod
        window_hash = (base * window_hash + ord(text[i])) % mod

    # Скользящее окно
    for i in range(n - m + 1):
        # Если хеши совпали — проверяем посимвольно (защита от коллизий)
        if pattern_hash == window_hash:
            match = True
            for k in range(m):
                comparisons += 1
                if text[i + k] != pattern[k]:
                    match = False
                    break
            if match:
                occurrences.append(i)

        # Пересчитываем хеш для следующего окна
        if i < n - m:
            window_hash = (base * (window_hash - ord(text[i]) * h) + ord(text[i + m])) % mod
            # В Python отрицательный остаток нужно приводить к положительному
            if window_hash < 0:
                window_hash += mod

    return occurrences, comparisons


def bad_char_table(pattern: str) -> dict[str, int]:
    """Таблица плохого символа: для каждого символа шаблона — индекс его
    последнего вхождения в pattern. Используется Бойером–Муром для сдвига.
    """
    table = {}
    for i, char in enumerate(pattern):
        table[char] = i  # Запоминаем последнее вхождение
    return table


def boyer_moore_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Бойера–Мура: сравнение с конца шаблона, сдвиг по эвристике
    плохого символа (сдвиг всегда не меньше 1).

    Эвристика хорошего суффикса — дополнительное требование уровня «10»
    рубрики; добавьте её отдельной таблицей и берите максимум сдвигов.
    Ожидаемая сложность: TODO (средний и худший случаи).
    """
    if not pattern:
        return [], 0

    n = len(text)
    m = len(pattern)
    occurrences = []
    comparisons = 0
    bc_table = bad_char_table(pattern)

    i = 0  # сдвиг шаблона относительно текста
    while i <= n - m:
        j = m - 1  # начинаем сравнение с конца шаблона

        while j >= 0:
            comparisons += 1
            if text[i + j] != pattern[j]:
                break
            j -= 1

        if j < 0:
            # Нашли вхождение
            occurrences.append(i)
            # Сдвигаем на 1 для поиска перекрывающихся вхождений
            i += 1
        else:
            # Эвристика плохого символа
            bad_char = text[i + j]
            bad_char_idx = bc_table.get(bad_char, -1)
            # Сдвиг должен быть хотя бы 1
            shift = max(1, j - bad_char_idx)
            i += shift

    return occurrences, comparisons


# ---------------------------------------------------------------------------
# 2. Репрезентативные тесты и инварианты (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------


def reference_occurrences(text: str, pattern: str) -> list[int]:
    """Эталон из стандартной библиотеки: все вхождения через str.find
    с шагом 1 (перекрывающиеся вхождения учитываются)."""
    if not pattern:
        return []
    result = []
    pos = text.find(pattern)
    while pos != -1:
        result.append(pos)
        pos = text.find(pattern, pos + 1)
    return result


def self_check() -> None:
    """Граничные и типовые случаи + сверка всех алгоритмов с эталоном."""
    # эталон сам по себе должен вести себя ожидаемо
    assert reference_occurrences("aaaa", "aa") == [0, 1, 2]
    assert reference_occurrences("abc", "abcd") == []

    # префикс-функция: классические примеры (проверьте вручную на бумаге)
    assert prefix_function("abcabcd") == [0, 0, 0, 1, 2, 3, 0]
    assert prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3]

    algorithms = [naive_search, kmp_search, rabin_karp_search, boyer_moore_search]
    for search in algorithms:
        name = search.__name__
        occ, _ = search("aaaa", "aa")
        assert occ == [0, 1, 2], f"{name}: перекрывающиеся вхождения теряются"
        occ, _ = search("abc", "abc")
        assert occ == [0], f"{name}: шаблон, равный тексту"
        occ, _ = search("abc", "abcd")
        assert occ == [], f"{name}: шаблон длиннее текста"
        occ, _ = search("", "a")
        assert occ == [], f"{name}: пустой текст"
        occ, _ = search("abc", "")
        assert occ == [], f"{name}: пустой шаблон (инвариант заготовки)"

    # сверка с эталоном на случайных строках над малым алфавитом:
    # короткий алфавит провоцирует и перекрытия, и коллизии хешей
    rng = random.Random(0)
    for _ in range(300):
        text = "".join(rng.choice("ab") for _ in range(rng.randint(1, 60)))
        pattern = "".join(rng.choice("ab") for _ in range(rng.randint(1, 5)))
        expected = reference_occurrences(text, pattern)
        for search in algorithms:
            occ, comparisons = search(text, pattern)
            assert occ == expected, (
                f"{search.__name__}: text={text!r}, pattern={pattern!r}, "
                f"получено {occ}, ожидалось {expected}"
            )
            assert comparisons >= 0
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 3. Данные по варианту и бенчмарк (методика — docs/reproducibility.md;
#    полные наборы по варианту генерирует scripts/generate_data.py)
# ---------------------------------------------------------------------------

TEXT_SIZE = 100_000
PATTERN_LENGTHS = [4, 16, 64]
REPEATS = 5

# небольшой лексикон для естественно-подобного текста (частоты символов
# и длины слов ближе к обычному тексту, чем равномерный случайный шум)
LEXICON = [
    "data", "search", "pattern", "index", "hash", "log", "event", "system",
    "error", "server", "signal", "buffer", "stream", "packet", "record",
]


def make_small_alphabet_text(rng: random.Random, length: int) -> str:
    """Текст над малым алфавитом {a, b} — худший режим для наивного поиска."""
    return "".join(rng.choice("ab") for _ in range(length))


def make_natural_text(rng: random.Random, length: int) -> str:
    """Естественно-подобный текст: случайные слова лексикона через пробел."""
    words = []
    total = 0
    while total < length:
        word = rng.choice(LEXICON)
        words.append(word)
        total += len(word) + 1
    return " ".join(words)[:length]


def plant_pattern(rng: random.Random, text: str, pattern: str, count: int) -> str:
    """Вставить count гарантированных вхождений шаблона в копию текста."""
    chars = list(text)
    for _ in range(count):
        pos = rng.randrange(0, len(chars) - len(pattern) + 1)
        chars[pos:pos + len(pattern)] = pattern
    return "".join(chars)


def bench(search, text: str, pattern: str) -> float:
    """Медиана времени выполнения search(text, pattern) по REPEATS запускам."""
    search(text, pattern)  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        search(text, pattern)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int) -> None:
    rng = random.Random(seed)
    texts = {
        "малый алфавит (ab)": make_small_alphabet_text(rng, TEXT_SIZE),
        "естественно-подобный": make_natural_text(rng, TEXT_SIZE),
    }
    algorithms = [
        ("наивный", naive_search),
        ("КМП", kmp_search),
        ("Рабин–Карп", rabin_karp_search),
        ("Бойер–Мур", boyer_moore_search),
    ]

    # Словарь для сбора данных: data[тип_текста][имя_алгоритма] = {"m": [], "comps": [], "time": []}
    plot_data = {text_name: {algo_name: {"m": [], "comps": [], "time": []} for algo_name, _ in algorithms} for text_name
                 in texts}

    for text_name, text in texts.items():
        for m in PATTERN_LENGTHS:
            start = rng.randrange(0, len(text) - m + 1)
            pattern = text[start:start + m]
            sample = plant_pattern(rng, text, pattern, 5)

            print(f"\nТекст: {text_name}, |T| = {len(sample)}, |P| = {m}")
            for name, search in algorithms:
                occurrences, comparisons = search(sample, pattern)
                t = bench(search, sample, pattern)
                print(f"  {name:<12} вхождений = {len(occurrences):>5}  "
                      f"сравнений = {comparisons:>10}  t = {t:.6f} c")

                # Сохраняем данные для графиков
                plot_data[text_name][name]["m"].append(m)
                plot_data[text_name][name]["comps"].append(comparisons)
                plot_data[text_name][name]["time"].append(t)

    # === ПОСТРОЕНИЕ ГРАФИКОВ ===
    print("\nПостроение графиков...")

    # Цвета для линий (чтобы графики были красивыми)
    colors = {"наивный": "red", "КМП": "blue", "Рабин–Карп": "green", "Бойер–Мур": "purple"}

    for text_name in texts.keys():
        # 1. График: Число сравнений от длины шаблона
        plt.figure(figsize=(8, 5))
        for name, _ in algorithms:
            data = plot_data[text_name][name]
            plt.plot(data["m"], data["comps"], marker='o', label=name, color=colors[name])

        plt.xlabel('Длина шаблона (m)')
        plt.ylabel('Число сравнений символов')
        plt.title(f'Сравнения символов: {text_name}')
        plt.legend()
        plt.grid(True, ls="--", alpha=0.7)
        plt.savefig(f'graph_lab7_comps_{text_name[:5]}.png', dpi=150)
        plt.close()

        # 2. График: Время от длины шаблона (логарифмическая шкала Y)
        plt.figure(figsize=(8, 5))
        for name, _ in algorithms:
            data = plot_data[text_name][name]
            plt.plot(data["m"], data["time"], marker='s', label=name, color=colors[name])

        plt.yscale('log')
        plt.xlabel('Длина шаблона (m)')
        plt.ylabel('Время (сек, log)')
        plt.title(f'Время поиска: {text_name}')
        plt.legend()
        plt.grid(True, ls="--", alpha=0.7)
        plt.savefig(f'graph_lab7_time_{text_name[:5]}.png', dpi=150)
        plt.close()

    print("Сохранены графики: graph_lab7_comps_*.png, graph_lab7_time_*.png")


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
