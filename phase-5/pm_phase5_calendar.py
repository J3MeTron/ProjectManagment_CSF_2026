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



ROLES = {"backend":480, "frontend":480, "analyst_pm":480, "qa":240}
DEFER = {"UC5", "UC11", "UC13"}

def on_shift(t, daily):
    day, off = divmod(t, 480)
    return t if off < daily else (day + 1) * 480

def task_end(t, effort, daily):
    day, off = divmod(t, 480)
    assert off < daily
    last, index = divmod(off + effort - 1, daily)
    return (day + last) * 480 + index + 1

def task_effort(start, finish, daily):
    def elapsed(t):
        day, off = divmod(t, 480)
        return day * daily + min(off, daily)
    return elapsed(finish) - elapsed(start)

def schedule_shift(tasks, caps, priority, shift):
    placed, remaining = {}, set(tasks)
    while remaining:
        k = min((j for j in remaining if all(p in placed for p in tasks[j][1])),
                key=lambda j: priority[j])
        effort, preds, req = tasks[k]
        earliest = max((placed[p][1] for p in preds), default=0)
        daily = min((shift[r] for r in req), default=480)
        starts = sorted({on_shift(earliest, daily)} |
                        {on_shift(b, daily) for _, b in placed.values() if b > earliest})
        for a in starts:
            b = task_end(a, effort, daily)
            # All roles in these inputs have one person. Reserve continuously along
            # the axis, including tester off-shift hours, when no QA task can work.
            if all(not (a < y and x < b and req.keys() & tasks[j][2].keys())
                   for j, (x, y) in placed.items()):
                placed[k] = (a, b)
                break
        else:
            raise AssertionError("cannot place task")
        remaining.remove(k)
    return placed

def validate_shift(placed, tasks, caps, shift):
    # Reuse the independent event sweep with each task's scheduled interval.
    intervals = {k: (b-a, tasks[k][1], tasks[k][2]) for k,(a,b) in placed.items()}
    validate(placed, intervals, caps)
    for k,(a,b) in placed.items():
        d, _, req = tasks[k]
        daily = min((shift[r] for r in req), default=480)
        assert on_shift(a, daily) == a and task_effort(a,b,daily) == d, k

def solve_shift(tasks, caps, origin, trials, seed):
    if any(n != 1 for n in caps.values()) or set(caps) != set(ROLES):
        raise ValueError("this input model requires one person for each of the four roles")
    d, p, req = tasks["MANAGEMENT"]
    if p or req != {"analyst_pm":1}:
        raise ValueError("management must be independently spread over the project")
    core = {k:v for k,v in tasks.items() if k != "MANAGEMENT"}
    if any("MANAGEMENT" in v[1] for v in core.values()):
        raise ValueError("management overhead must not block project activities")
    net = network(core)
    keys = priorities(core, caps, net)
    rng = random.Random(seed)
    scores, best = {}, None
    work_days = lambda a,b: len([i for i in range(a//480,(b+479)//480)
                                 if min(b,(i+1)*480)>max(a,i*480)])
    for name in list(keys) + [f"random:{i+1}" for i in range(trials)]:
        key = keys.get(name)
        if key is None:
            key = {k:rng.random() for k in sorted(core)}
        for defer_first in (False, True):
            label = name + ("/core-first" if defer_first else "")
            priority = {k:(int(defer_first and k in DEFER),key[k],k) for k in core}
            placed = schedule_shift(core,caps,priority,ROLES)
            validate_shift(placed,core,caps,ROLES)
            score = max(b for a,b in placed.values())
            tie = sum(placed[k][1] for k in core if k.startswith("UC") and k not in DEFER)
            scores[label]=score
            if best is None or (score,tie) < best[0]:
                best = (score,tie),label,placed
    (finish,_), name, placed = best
    # Spread the independently tracked analyst/PM effort over free work time
    # after stories, balanced by weekday. It is not a predecessor of release.
    first = placed["UX"][1]
    chunks = [(max(first,i*480),min(finish,(i+1)*480))
              for i in range(first//480,(finish+479)//480)]
    spans = []
    left = d
    for i,(a,b) in enumerate(chunks):
        n = len(chunks)-i
        take = min(max(0,b-a),(left+n-1)//n)
        if take:
            spans.append((a,a+take))
            left -= take
    assert left == 0
    assert all(not (x < b and a < y) for a,b in spans
               for k,(x,y) in placed.items() if core[k][2].get("analyst_pm"))
    assert sum(b-a for a,b in spans) == d and all(b <= finish for a,b in spans)
    def row(k,a,b):
        effort, pred, resource = tasks[k]
        return {"id":k,"effort_h":round(effort/60,4),"start":calendar(origin,a),
                "finish":calendar(origin,b,True),"predecessors":pred,"resources":resource,
                "start_project_minute":a,"finish_project_minute":b}
    rows=[row(k,a,b) for k,(a,b) in placed.items()]
    rows.append(row("MANAGEMENT",spans[0][0],spans[-1][1]) |
                {"allocations":[{"start":calendar(origin,a),"finish":calendar(origin,b,True),
                                 "minutes":b-a} for a,b in spans]})
    assert len(rows)==len(tasks)
    assert sum(v[0] for v in tasks.values())==30294
    return {"start":calendar(origin,0), "finish":calendar(origin,finish,True),
            "project_clock_hours":round(finish/60,4), "workdays_touched":work_days(0,finish),
            "team_effort_hours":round(sum(v[0] for v in tasks.values())/60,4),
            "qa_effort_hours":sum(v[0] for v in tasks.values() if v[2].get("qa"))/60,
            "best_priority_rule":name, "random_seed":seed,
            "candidate_count":len(scores),"heuristics_minutes":{k:v for k,v in scores.items() if not k.startswith("random")},
            "random_best_minutes":min((v for k,v in scores.items() if k.startswith("random")),default=None),
            "tasks":sorted(rows,key=lambda x:(x["start_project_minute"],x["id"]))}

def live_main():
    parser = argparse.ArgumentParser(description="Phase 5: one-person roles and 4h/day tester")
    parser.add_argument("tasks")
    parser.add_argument("capacities")
    parser.add_argument("--start", default="2026-11-01")
    parser.add_argument("--random-trials",type=int,default=500)
    parser.add_argument("--seed",type=int,default=42)
    a=parser.parse_args()
    if a.random_trials<0:
        parser.error("negative trials")
    tasks,caps=read_inputs(a.tasks,a.capacities)
    print(json.dumps(solve_shift(tasks,caps,date.fromisoformat(a.start),a.random_trials,a.seed),
                     ensure_ascii=False,indent=2))

if __name__ == "__main__":
    live_main()
