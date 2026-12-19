#!/usr/bin/env python3
"""Phase 5: serial scheduling with renewable people resources (Python 3.10+).

Inputs are prepared by the team; this tool does not invent tasks or estimates.
Tasks CSV (UTF-8/BOM): id,duration_hours,predecessors,resources
  ID: unique string; duration: positive hours in whole-minute increments.
  predecessors: semicolon-separated IDs; empty if none.
  resources: semicolon-separated role=count pairs; names match capacities JSON.
Capacities JSON: {"analyst": 1, "developer": 2}, with positive integer counts.
Run:
  python3 pm_phase5_schedule.py tasks.csv capacities.json --start YYYY-MM-DD
  python3 pm_phase5_schedule.py --self-test
Stdout: JSON with makespans, best schedule and calendar timestamps.
Calendar: local time, Mon–Fri 09:00–17:00, no holidays; a weekend start rolls
forward. Tasks are non-preemptive in work time: weekends and nights are paused.
One task occupies its required headcounts for its full work-time duration.
The reported winner is best among tested rules, not a proof of optimality.
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from fractions import Fraction


RULES = "SLK FREE LST LFT LSTLFT GRPW LPT MIS GRD GRWC GCRWC ROT".split()


def read_inputs(task_file, capacity_file):
    with open(capacity_file, encoding="utf-8-sig") as file:
        caps = json.load(file)
    if not isinstance(caps, dict) or not caps or any(
        not isinstance(role, str) or not role or role != role.strip()
        or type(n) is not int or n <= 0 for role, n in caps.items()
    ):
        raise ValueError("capacities JSON must map nonempty role names to positive integers")
    tasks = {}
    with open(task_file, newline="", encoding="utf-8-sig") as file:
        rows = csv.DictReader(file)
        if not {"id", "duration_hours", "predecessors", "resources"} <= set(rows.fieldnames or []):
            raise ValueError("required CSV fields: id,duration_hours,predecessors,resources")
        for line, row in enumerate(rows, 2):
            def get(k):
                if row[k] is None:
                    raise ValueError(f"line {line}: missing field {k}")
                return row[k].strip()
            key = get("id")
            if not key or key in tasks or ";" in key:
                raise ValueError(f"line {line}: empty, duplicate or invalid ID {key!r}")
            mins = Decimal(get("duration_hours")) * 60
            if not mins.is_finite() or mins <= 0 or mins != mins.to_integral_value():
                raise ValueError(f"{key}: duration must be positive and resolve to whole minutes")
            pred = [s.strip() for s in get("predecessors").split(";") if s.strip()]
            if len(set(pred)) != len(pred):
                raise ValueError(f"{key}: repeated predecessor")
            req = {}
            for entry in get("resources").split(";"):
                if not entry.strip():
                    continue
                role, count = (x.strip() for x in entry.split("=", 1))
                if role not in caps or role in req:
                    raise ValueError(f"{key}: unknown or repeated role {role!r}")
                req[role] = int(count)
                if not 1 <= req[role] <= caps[role]:
                    raise ValueError(f"{key}: requirement for {role} exceeds capacity or is nonpositive")
            tasks[key] = (int(mins), tuple(pred), req)
    if not tasks:
        raise ValueError("no tasks in the input")
    return tasks, caps


def network(tasks):
    """Compute precedence-only CPM values for priority rules."""
    nexts = {k: [] for k in tasks}
    left = {}
    for k, (_, preds, _) in tasks.items():
        left[k] = len(preds)
        for p in preds:
            if p not in tasks:
                raise ValueError(f"{k}: unknown predecessor {p!r}")
            nexts[p].append(k)
    ready = sorted(k for k in tasks if left[k] == 0)
    order = []
    while ready:
        k = ready.pop()
        order.append(k)
        for s in sorted(nexts[k], reverse=True):
            left[s] -= 1
            if left[s] == 0:
                ready.append(s)
    if len(order) != len(tasks):
        raise ValueError("precedence relationships contain a cycle")
    es, ef, ls, lf = {}, {}, {}, {}
    for k in order:
        d, preds, _ = tasks[k]
        es[k] = max((ef[p] for p in preds), default=0)
        ef[k] = es[k] + d
    horizon = max(ef.values())
    for k in reversed(order):
        lf[k] = min((ls[s] for s in nexts[k]), default=horizon)
        ls[k] = lf[k] - tasks[k][0]
    return nexts, es, ef, ls, lf, horizon


def priorities(tasks, caps, net):
    nexts, es, ef, ls, lf, horizon = net
    weights = {k: sum(req.values()) for k, (_, _, req) in tasks.items()}
    keys = {rule: {} for rule in RULES}
    for k, (d, _, req) in tasks.items():
        values = (
            ls[k] - es[k], min((es[s] for s in nexts[k]), default=horizon) - ef[k],
            ls[k], lf[k], ls[k] + lf[k], -d - sum(tasks[s][0] for s in nexts[k]),
            -d, -len(nexts[k]), -d * weights[k], -weights[k],
            -weights[k] - sum(weights[s] for s in nexts[k]),
            -sum((Fraction(n, caps[role]) for role, n in req.items()), Fraction(0)) / d,
        )
        for rule, value in zip(RULES, values):
            keys[rule][k] = value
    return keys


def fits(k, start, schedule, tasks, caps):
    d, _, req = tasks[k]
    end = start + d
    for role, amount in req.items():
        changes = defaultdict(int)
        for j, (a, b) in schedule.items():
            n = tasks[j][2].get(role, 0)
            if n and a < end and start < b:
                changes[max(a, start)] += n
                changes[min(b, end)] -= n
        use = 0
        for t in sorted(changes):
            use += changes[t]
            if t < end and use + amount > caps[role]:
                return False
    return True


def serial(tasks, caps, priority):
    """Pick a precedence-eligible task then place it at its earliest feasible time."""
    placed = {}
    remaining = set(tasks)
    while remaining:
        k = min((j for j in remaining if all(p in placed for p in tasks[j][1])),
                key=lambda j: (priority[j], j))
        d, preds, _ = tasks[k]
        earliest = max((placed[p][1] for p in preds), default=0)
        # Feasibility can first improve only when a running task finishes.
        candidates = sorted({earliest} | {b for _, b in placed.values() if b > earliest})
        start = next(t for t in candidates if fits(k, t, placed, tasks, caps))
        placed[k] = (start, start + d)
        remaining.remove(k)
    return placed


def validate(schedule, tasks, caps):
    if schedule.keys() != tasks.keys():
        raise AssertionError("a task is missing or duplicated")
    for k, (a, b) in schedule.items():
        d, preds, _ = tasks[k]
        if a < 0 or b - a != d or any(schedule[p][1] > a for p in preds):
            raise AssertionError(f"invalid duration or precedence: {k}")
    events = defaultdict(lambda: defaultdict(int))
    for k, (a, b) in schedule.items():
        for role, n in tasks[k][2].items():
            events[a][role] += n
            events[b][role] -= n
    load = defaultdict(int)
    for t, changes in sorted(events.items()):
        for role, diff in changes.items():
            load[role] += diff
            if not 0 <= load[role] <= caps[role]:
                raise AssertionError(f"resource capacity exceeded: {role} at minute {t}")


def calendar(origin, minutes, is_end=False):
    while origin.weekday() >= 5:
        origin += timedelta(days=1)
    days, offset = divmod(minutes, 480)
    if is_end and minutes > 0 and offset == 0:
        days, offset = days - 1, 480
    weeks, weekdays = divmod(origin.weekday() + days, 5)
    day = origin - timedelta(days=origin.weekday()) + timedelta(weeks=weeks, days=weekdays)
    return (datetime.combine(day, time(9)) + timedelta(minutes=offset)).isoformat(timespec="minutes")


def solve(tasks, caps, origin, trials, seed):
    net = network(tasks)
    names = priorities(tasks, caps, net)
    winner = None
    tested = {}
    for name in RULES:
        schedule = serial(tasks, caps, names[name])
        validate(schedule, tasks, caps)
        score = max(b for _, b in schedule.values())
        tested[name] = score
        if winner is None or score < winner[0]:
            winner = (score, name, schedule)
    rng = random.Random(seed)
    random_best = None
    for i in range(trials):
        priority = {k: rng.random() for k in sorted(tasks)}
        schedule = serial(tasks, caps, priority)
        validate(schedule, tasks, caps)
        score = max(b for _, b in schedule.values())
        random_best = score if random_best is None else min(random_best, score)
        if score < winner[0]:
            winner = (score, f"random:{i + 1}", schedule)
    score, name, schedule = winner
    return {
        "seed": seed, "random_trials": trials, "best_rule": name,
        "duration_minutes": score, "duration_work_hours": round(score / 60, 6),
        "duration_8h_days": round(score / 480, 6),
        "finish": calendar(origin, score, True),
        "precedence_only_bound_minutes": net[-1],
        "heuristics_minutes": tested, "random_best_minutes": random_best,
        "tasks": [
            {"id": k, "start_minutes": a, "finish_minutes": b,
             "start": calendar(origin, a), "finish": calendar(origin, b, True),
             "predecessors": tasks[k][1], "resources": tasks[k][2]}
            for k, (a, b) in sorted(schedule.items(), key=lambda item: (item[1][0], item[0]))
        ],
    }


def self_test():
    from tempfile import TemporaryDirectory
    from pathlib import Path
    with TemporaryDirectory() as temp:
        t, c = Path(temp) / "tasks.csv", Path(temp) / "capacities.json"
        t.write_text("id,duration_hours,predecessors,resources\n"
                     "a,8,,dev=1\nb,4,,dev=1\nc,2,a;b,qa=1\n", encoding="utf-8")
        c.write_text('{"dev":1,"qa":1}', encoding="utf-8")
        tasks, caps = read_inputs(t, c)
        out = solve(tasks, caps, date(2026, 12, 18), 30, 42)
        assert out["duration_minutes"] == 840 and out["finish"] == "2026-12-21T15:00"
        assert out == solve(tasks, caps, date(2026, 12, 18), 30, 42)
        assert calendar(date(2026, 12, 18), 480, True) == "2026-12-18T17:00"
        assert calendar(date(2026, 12, 18), 480) == "2026-12-21T09:00"
        assert calendar(date(2026, 12, 19), 0) == "2026-12-21T09:00"
        try:
            validate({"a": (0, 480), "b": (0, 240), "c": (480, 600)}, tasks, caps)
        except AssertionError:
            pass
        else:
            raise AssertionError("accepted oversubscribed role")
        try:
            network({"a": (1, ("b",), {}), "b": (1, ("a",), {})})
        except ValueError:
            pass
        else:
            raise AssertionError("accepted a cycle")
    print("Synthetic self-test passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tasks", nargs="?")
    parser.add_argument("capacities", nargs="?")
    parser.add_argument("--start", help="calendar start in YYYY-MM-DD")
    parser.add_argument("--random-trials", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.tasks and args.capacities and args.start) or args.random_trials < 0:
        parser.error("provide both input files and --start; trials must be nonnegative")
    try:
        tasks, caps = read_inputs(args.tasks, args.capacities)
        out = solve(tasks, caps, date.fromisoformat(args.start), args.random_trials, args.seed)
    except (ValueError, ArithmeticError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
