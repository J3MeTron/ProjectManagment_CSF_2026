#!/usr/bin/env python3
"""Фаза 4 — два прогноза Монте-Карло, Python 3, без зависимостей.

    python3 pm_phase4_forecast.py history.csv estimates.csv --runs 20000 --seed 42
    python3 pm_phase4_forecast.py --self-test

history.csv: week,done_count,person_hours
    week — дата начала недели ГГГГ-ММ-ДД. Включите каждую прошедшую неделю,
    включая недели с нулевой выработкой. Часы — суммарные человеко-часы
    команды за неделю; count — число задач, завершённых именно в эту неделю.
estimates.csv: task_id,optimistic,most_likely,pessimistic
    Одна строка на каждую учебную задачу фазы 5. Все три оценки — в
    человеко-часах всей команды для одной задачи, не трудозатраты разработки
    самого продукта. Используйте подтверждённые командой оценки.
Оба файла: CSV UTF-8, разделитель столбцов запятая, десятичная точка.

Каждая запись истории имеет одинаковый вес. Модель 1 каждую неделю
сэмплирует число закрытий и вычитает его из остатка. Модель 2 в каждом
прогоне заново сэмплирует трудоёмкости задач из треугольных распределений,
а каждую неделю — бюджет человеко-часов. Остаток работы переходит
на следующую неделю. Пул часов общий: в модели нет зависимостей задач,
выходных внутри недели или индивидуальных ограничений. Это прогноз по
эмпирическим данным, не статистический доверительный интервал.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date
import json
import math
from pathlib import Path
import random


def csv_rows(path, fields):
    with open(path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, strict=True)
        headers = reader.fieldnames or []
        if any(headers.count(name) != 1 for name in fields):
            raise ValueError(f"{path}: нужны уникальные колонки {', '.join(fields)}")
        for row in reader:
            if None in row or any(row[name] is None or not row[name].strip() for name in fields):
                raise ValueError(f"{path}:{reader.line_num}: пропущены значения или лишние разделители")
            yield reader.line_num, [row[name].strip() for name in fields]


def nonnegative(value):
    x = float(value)
    if not math.isfinite(x) or x < 0:
        raise ValueError("требуется конечное неотрицательное число")
    return x


def read_history(path):
    history = {}
    for line, (week, count, hours) in csv_rows(path, ("week", "done_count", "person_hours")):
        try:
            when = date.fromisoformat(week)
            if week != when.isoformat():
                raise ValueError("week: ожидается ГГГГ-ММ-ДД")
            count = int(count)
            if count < 0:
                raise ValueError("done_count: ожидается целое число >= 0")
            if when in history:
                raise ValueError("повтор недели")
            history[when] = (count, nonnegative(hours))
        except ValueError as exc:
            raise ValueError(f"{path}:{line}: {exc}") from exc
    if not history:
        raise ValueError(f"{path}: нет недель")
    dates = sorted(history)
    for a, b in zip(dates, dates[1:]):
        if (b - a).days != 7:
            raise ValueError(f"{path}: между {a} и {b} не 7 дней; добавьте пропущенные недели по факту")
    return tuple(zip(*(history[when] for when in dates)))


def read_estimates(path):
    seen = set()
    triples = []
    fields = ("task_id", "optimistic", "most_likely", "pessimistic")
    for line, (task, *values) in csv_rows(path, fields):
        try:
            if task in seen:
                raise ValueError("повтор task_id")
            low, mode, high = map(nonnegative, values)
            if not (low <= mode <= high and high > 0):
                raise ValueError("ожидается 0 <= optimistic <= most_likely <= pessimistic и pessimistic > 0")
        except ValueError as exc:
            raise ValueError(f"{path}:{line}: {exc}") from exc
        seen.add(task)
        triples.append((low, mode, high))
    if not triples:
        raise ValueError(f"{path}: нет задач")
    return triples


def finish_week(target, support, rng, limit):
    """Расходуем недельный бюджет, пока не выполнен весь объём."""
    if target <= 0:
        return 0
    if not any(support):
        return None
    eps = 8 * math.ulp(float(target))
    for week in range(1, limit + 1):
        target -= rng.choice(support)
        if target <= eps:
            return week
    return None


def summary(samples):
    frequencies = Counter(x for x in samples if x is not None)
    n = len(samples)

    def percentile(p):
        # Дискретный квантиль: первый срок, к которому выполнено >= p% прогонов.
        required = (p * n + 99) // 100
        total = 0
        for week, count in sorted(frequencies.items()):
            total += count
            if total >= required:
                return week
        return None  # Не достигнут до горизонта, а не «0 недель».

    return {
        "p50_weeks": percentile(50),
        "p80_weeks": percentile(80),
        "p95_weeks": percentile(95),
        "completion_fraction": sum(frequencies.values()) / n,
        "finished_runs_by_week": dict(sorted(frequencies.items())),
    }


def analyze(counts, hours, triples, runs, seed, max_weeks):
    count_rng = random.Random(seed)
    hours_rng = random.Random(seed + 1)
    count_outcomes = []
    hour_outcomes = []
    for _ in range(runs):
        count_outcomes.append(finish_week(len(triples), counts, count_rng, max_weeks))
        workload = math.fsum(
            low if low == high else hours_rng.triangular(low, high, mode)
            for low, mode, high in triples
        )
        hour_outcomes.append(finish_week(workload, hours, hours_rng, max_weeks))
    by_count, by_hours = summary(count_outcomes), summary(hour_outcomes)
    a, b = by_count["p80_weeks"], by_hours["p80_weeks"]
    return {
        "historical_weeks": len(counts),
        "task_count": len(triples),
        "empirical_weekly_completed_frequency": dict(sorted(Counter(counts).items())),
        "empirical_weekly_hours_frequency": dict(sorted(Counter(hours).items())),
        "runs": runs,
        "seed": seed,
        "max_weeks": max_weeks,
        "by_completed_tasks": by_count,
        "by_person_hours": by_hours,
        "p80_hours_minus_count_weeks": b - a if a is not None and b is not None else None,
    }


def self_test():
    # Только синтетика. Три задачи: 3 закрытия при двух/неделю — 2 недели;
    # 3 x 3 человеко-часа при 4/неделю — 3 недели с переносом остатка.
    deterministic = analyze((2, 2), (4.0, 4.0), [(3.0, 3.0, 3.0)] * 3, 10, 20, 10)
    assert deterministic["by_completed_tasks"]["p80_weeks"] == 2, deterministic
    assert deterministic["by_person_hours"]["p80_weeks"] == 3, deterministic
    assert deterministic["p80_hours_minus_count_weeks"] == 1, deterministic
    assert summary([1, 1, 2, 2, None])["p80_weeks"] == 2
    assert summary([1, 1, 2, None, None])["p80_weeks"] is None
    assert finish_week(5, (0,), random.Random(0), 2) is None
    assert finish_week(4.5, (2,), random.Random(0), 2) is None
    inputs = ((2, 0, 3), (2.5, 0.0, 5.0), [(1.0, 2.0, 5.0)] * 3, 100, 8, 15)
    assert analyze(*inputs) == analyze(*inputs)
    print("OK: синтетические проверки пройдены; это не расчёт по данным команды.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("history", type=Path, nargs="?")
    parser.add_argument("estimates", type=Path, nargs="?")
    parser.add_argument("--runs", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-weeks", type=int, default=520, help="Горизонт; null в P80 означает, что порог не достигнут.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        if args.history is not None or args.estimates is not None:
            parser.error("--self-test запускается без CSV-файлов")
        self_test()
        return
    if not args.history or not args.estimates or args.runs < 1 or args.max_weeks < 1:
        parser.error("нужны два CSV; --runs и --max-weeks должны быть положительными")
    try:
        counts, hours = read_history(args.history)
        result = analyze(counts, hours, read_estimates(args.estimates), args.runs, args.seed, args.max_weeks)
    except (OSError, ValueError, OverflowError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
