# -*- coding: utf-8 -*-
"""
Бенчмарк пошуку підрядка: Боєр–Мур, Кнут–Морріс–Пратт (KMP) та Рабін–Карп.

Приклади запуску:
    # За замовчуванням (очікує файли 'стаття 1.txt' і 'стаття 2.txt' у поточній теці)
    python algo-5.py

    # Власні файли та параметри
    python algo-5.py --files "стаття 1.txt" "стаття 2.txt" --existing-len 16 --repeat 7 --number 1
"""

import argparse
import re
import timeit
from statistics import mean
from pathlib import Path
from typing import List, Tuple, Dict, Callable

# -----------------------------
#  Реалізації алгоритмів
# -----------------------------

def boyer_moore_search(text: str, pattern: str) -> int:
    """Боєр–Мур із правилом «поганого символу» (спрощений варіант). Повертає індекс або -1."""
    m, n = len(pattern), len(text)
    if m == 0:
        return 0
    # Таблиця зсувів за «поганим символом»
    bad = {ch: i for i, ch in enumerate(pattern)}
    i = 0
    while i <= n - m:
        j = m - 1
        while j >= 0 and pattern[j] == text[i + j]:
            j -= 1
        if j < 0:
            return i
        # зсув = max(1, j - last_index_of(text[i+j]))
        shift = j - bad.get(text[i + j], -1)
        i += shift if shift > 0 else 1
    return -1


def kmp_search(text: str, pattern: str) -> int:
    """Кнут–Морріс–Пратт. Повертає індекс або -1."""
    m = len(pattern)
    if m == 0:
        return 0

    # Побудова масиву LPS (довжини найдовшого префікса, що є суфіксом)
    lps = [0] * m
    length = 0
    i = 1
    while i < m:
        if pattern[i] == pattern[length]:
            length += 1
            lps[i] = length
            i += 1
        elif length:
            length = lps[length - 1]
        else:
            lps[i] = 0
            i += 1

    # Пошук
    i = j = 0
    n = len(text)
    while i < n:
        if text[i] == pattern[j]:
            i += 1
            j += 1
            if j == m:
                return i - j
        else:
            if j:
                j = lps[j - 1]
            else:
                i += 1
    return -1


def rabin_karp_search(text: str, pattern: str) -> int:
    """Рабін–Карп із рухомим хешем (base 256, просте mod). Повертає індекс або -1."""
    n, m = len(text), len(pattern)
    if m == 0:
        return 0
    if m > n:
        return -1

    base = 256
    mod = 1_000_000_007

    # base^(m-1) % mod
    h = pow(base, m - 1, mod)

    # початкові хеші
    p_hash = 0
    t_hash = 0
    for i in range(m):
        p_hash = (p_hash * base + ord(pattern[i])) % mod
        t_hash = (t_hash * base + ord(text[i])) % mod

    # ковзне вікно
    for s in range(n - m + 1):
        if p_hash == t_hash:
            # перевірка для уникнення хибних збігів
            if text[s:s + m] == pattern:
                return s
        if s < n - m:
            t_hash = (t_hash - ord(text[s]) * h) % mod
            t_hash = (t_hash * base + ord(text[s + m])) % mod
            if t_hash < 0:
                t_hash += mod
    return -1


ALGORITHMS: Dict[str, Callable[[str, str], int]] = {
    "Boyer–Moore": boyer_moore_search,
    "KMP": kmp_search,
    "Rabin–Karp": rabin_karp_search,
}

# -----------------------------
#  Вибір «наявного» та «вигаданого» підрядків
# -----------------------------

WORD_RE = re.compile(r"[A-Za-zА-Яа-яЇїІіЄєҐґ0-9]{6,}")

def pick_existing_pattern(text: str, min_len: int = 12) -> str:
    """
    Вибрати «наявний» підрядок із тексту:
    - бажано довге слово (>= min_len)
    - інакше взяти середній зріз довжини min_len
    """
    for m in WORD_RE.finditer(text):
        if len(m.group(0)) >= min_len:
            return m.group(0)[:min_len]
    # запасний варіант: середній зріз
    if len(text) >= min_len:
        mid = len(text) // 2
        return text[max(0, mid - min_len // 2): mid + (min_len - min_len // 2)]
    # на крайній випадок
    return text


def pick_missing_pattern(text: str) -> str:
    """
    Згенерувати підрядок, якого майже напевно немає в тексті.
    """
    candidate = "__NON_EXISTING_PATTERN__"
    while candidate in text:
        candidate += "_X"
    return candidate

# -----------------------------
#  Запуск бенчмарку
# -----------------------------

def time_algorithm(func: Callable[[str, str], int], text: str, pattern: str,
                   repeat: int, number: int) -> Tuple[float, bool]:
    """
    Виміряти час (мс) через timeit для заданого алгоритму.
    Повертає (середній_час_мс, чи_знайдено).
    """
    def runner():
        return func(text, pattern)

    t = timeit.repeat(stmt=runner, repeat=repeat, number=number)
    avg_ms = mean(t) * 1000.0 / number
    found = func(text, pattern) != -1
    return avg_ms, found


def benchmark_files(files: List[Path],
                    existing_len: int = 12,
                    repeat: int = 5,
                    number: int = 1) -> Tuple[List[Dict], str]:
    """
    Прогнати бенчмарк для кожного файлу та для двох підрядків (наявний/вигаданий).
    Повертає (рядки_результатів, markdown_звіт).
    """
    rows = []
    summary_per_text = {}
    for file in files:
        text = file.read_text(encoding="utf-8", errors="ignore")
        p_exist = pick_existing_pattern(text, min_len=existing_len)
        p_missing = pick_missing_pattern(text)

        for label, pattern in (("існує", p_exist), ("вигаданий", p_missing)):
            for name, algo in ALGORITHMS.items():
                avg_ms, found = time_algorithm(algo, text, pattern, repeat, number)
                rows.append({
                    "file": file.name,
                    "pattern": label,
                    "pattern_sample": pattern[:30] + ("…" if len(pattern) > 30 else ""),
                    "algo": name,
                    "found": found,
                    "avg_ms": avg_ms,
                })

        # найшвидший по файлу (усереднено по «існує» + «вигаданий»)
        per_algo = {}
        for name in ALGORITHMS.keys():
            times = [r["avg_ms"] for r in rows if r["file"] == file.name and r["algo"] == name]
            per_algo[name] = mean(times)
        fastest_name = min(per_algo, key=per_algo.get)
        summary_per_text[file.name] = (fastest_name, per_algo)

    # загальний переможець по всіх тестах
    overall = {}
    for name in ALGORITHMS.keys():
        times = [r["avg_ms"] for r in rows if r["algo"] == name]
        overall[name] = mean(times)
    overall_fastest = min(overall, key=overall.get)

    md = []
    md.append("# Звіт про бенчмарк пошуку підрядка")
    md.append("")
    md.append("Порівняно алгоритми: **Боєр–Мур (Boyer–Moore)**, **Кнут–Морріс–Пратт (KMP)**, **Рабін–Карп (Rabin–Karp)**.")
    md.append("")
    md.append("## Результати (середній час у мілісекундах)")
    md.append("")
    md.append("| Файл | Підрядок | Алгоритм | Знайдено | Середній час, мс | Зразок підрядка |")
    md.append("|------|----------|----------|----------|------------------|-----------------|")
    for r in rows:
        md.append(f"| {r['file']} | {r['pattern']} | {r['algo']} | {str(r['found'])} | "
                  f"{r['avg_ms']:.3f} | `{r['pattern_sample']}` |")

    md.append("")
    md.append("## Найшвидший для кожного тексту")
    md.append("")
    for fname, (winner, per_algo) in summary_per_text.items():
        md.append(f"- **{fname}**: найшвидший = **{winner}** "
                  f"(Boyer–Moore: {per_algo['Boyer–Moore']:.3f} мс, "
                  f"KMP: {per_algo['KMP']:.3f} мс, "
                  f"Rabin–Karp: {per_algo['Rabin–Karp']:.3f} мс)")
    md.append("")
    md.append("## Загальний переможець")
    md.append("")
    md.append(f"- Загалом найшвидший: **{overall_fastest}** "
              f"(Boyer–Moore: {overall['Boyer–Moore']:.3f} мс, "
              f"KMP: {overall['KMP']:.3f} мс, "
              f"Rabin–Karp: {overall['Rabin–Karp']:.3f} мс)")
    md.append("")
    md.append("## Висновки")
    md.append("")
    md.append(
        "- **KMP** зазвичай показує дуже стабільний час завдяки лінійній складності з невеликою сталою, "
        "особливо на довших взірцях.\n"
        "- **Боєр–Мур** часто виграє на довгих взірцях і великих абетках завдяки великим стрибкам; "
        "на коротких взірцях/текстах із багатьма юнікод-символами перевага може зменшуватися.\n"
        "- **Рабін–Карп** зручний для багатозразкового пошуку й простий у реалізації, але для одиночного взірця "
        "зазвичай програє через накладні витрати на хешування."
    )
    md.append("")
    md.append(
        "На практиці вбудований пошук підрядка в Python (оператори `in` / метод `.find`) реалізовано на C та "
        "він зазвичай швидший за чисто Python-реалізації. Цей бенчмарк створено для навчального порівняння."
    )

    return rows, "\n".join(md)

# -----------------------------
#  CLI
# -----------------------------

def print_table(rows: List[Dict]) -> None:
    """Надрукувати результат у вигляді простої таблиці (без сторонніх бібліотек)."""
    headers = ["Файл", "Підрядок", "Алгоритм", "Знайдено", "Середній час, мс", "Зразок підрядка"]
    data_rows = [
        [r["file"], r["pattern"], r["algo"], str(r["found"]),
         f"{r['avg_ms']:.3f}", r["pattern_sample"]]
        for r in rows
    ]
    widths = [max(len(h), max((len(row[i]) for row in data_rows), default=0))
              for i, h in enumerate(headers)]
    line = " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    sep = "-+-".join("-" * widths[i] for i in range(len(headers)))
    print(line)
    print(sep)
    for row in data_rows:
        print(" | ".join(row[i].ljust(widths[i]) for i in range(len(headers))))


def main():
    parser = argparse.ArgumentParser(
        description="Бенчмарк алгоритмів пошуку підрядка над текстовими файлами."
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=["стаття 1.txt", "стаття 2.txt"],
        help="Список шляхів до текстових файлів (за замовчуванням: 'стаття 1.txt' 'стаття 2.txt').",
    )
    parser.add_argument("--existing-len", type=int, default=12,
                        help="Мінімальна довжина автообраного «наявного» підрядка (стандарт: 12).")
    parser.add_argument("--repeat", type=int, default=5,
                        help="Кількість повторів для timeit.repeat (стандарт: 5).")
    parser.add_argument("--number", type=int, default=1,
                        help="Скільки разів виконувати за один повтор (стандарт: 1).")
    parser.add_argument("--report", type=str, default="substring_benchmark_report.md",
                        help="Ім'я вихідного markdown-звіту.")
    args = parser.parse_args()

    files = [Path(p) for p in args.files]
    for p in files:
        if not p.exists():
            raise FileNotFoundError(f"Файл не знайдено: {p}")

    rows, md = benchmark_files(files, existing_len=args.existing_len,
                               repeat=args.repeat, number=args.number)

    print("\nРезультати бенчмарку:")
    print_table(rows)

    Path(args.report).write_text(md, encoding="utf-8")
    print(f"\nMarkdown-звіт збережено у: {args.report}")


if __name__ == "__main__":
    main()
