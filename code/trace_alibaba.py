"""
Trace-driven arrivals from the Alibaba cluster trace v2018 (batch_task).

data/alibaba2018_batch_task_first20000.csv holds (start_time, duration) of the
first 20,000 terminated tasks of batch_task.csv (cluster-trace-v2018,
https://github.com/alibaba/clusterdata), ordered by start time. To rebuild it
from the original file:   python trace_alibaba.py --rebuild batch_task.csv

How the trace is used (no retraining; evaluation only):
* Arrival times: the trace has 1-s resolution, so tasks that start in the same
  second are spread uniformly inside that second (fixed jitter seed 2026).
  The gaps of each 300-task window are then scaled so that the window's MEAN
  rate equals the load under test (8, 14 or 20 tasks/s). The burst structure
  inside the window (zero/short gaps, quiet periods) is kept; only the level is
  set by the load, so the three loads stay comparable with the Poisson runs.
* Task classes: tasks are ranked by duration and split into five equal
  quintiles, shortest -> gas_emergency, ..., longest -> batch_cloud_analytics,
  so the class mix stays 20% each, as in Table 3, while long trace jobs map to
  heavy classes. Data size and CPU demand are drawn per class as in Table 3.
* Episode e uses 300 consecutive trace tasks starting at window
  round(e * 66 / 30) * 300 (30 non-overlapping windows spread over the trace).
"""
import csv
import os
import sys

import numpy as np

PATH = os.path.join("data", "alibaba2018_batch_task_first20000.csv")
JITTER_SEED = 2026
_cache = {}


def _load():
    if "base" not in _cache:
        s, d = [], []
        with open(PATH, newline="") as f:
            for row in csv.DictReader(f):
                s.append(float(row["start_time"])); d.append(float(row["duration"]))
        s, d = np.array(s), np.array(d)
        rng = np.random.default_rng(JITTER_SEED)
        t = s + rng.uniform(0.0, 1.0, size=len(s))           # spread inside the 1-s bin
        order = np.argsort(t, kind="stable")
        t, d = t[order], d[order]
        rank = np.argsort(np.argsort(d + rng.uniform(0, 1e-3, size=len(d)), kind="stable"), kind="stable")
        types = (rank * 5) // len(d)                           # duration quintile -> class 0..4
        gaps = np.diff(t)
        _cache["base"] = (gaps / gaps.mean(), types.astype(int))   # unit-mean gaps
    return _cache["base"]


def trace_window(episode: int, rate: float, n_tasks: int = 300, n_windows_total: int = 66, n_episodes: int = 30):
    gaps, types = _load()
    w = int(round(episode * n_windows_total / n_episodes))
    i0 = w * n_tasks
    i0 = min(i0, len(types) - n_tasks)
    g = gaps[i0:i0 + n_tasks - 1]
    return g / g.mean() / rate, types[i0:i0 + n_tasks]


def rebuild(src, dst=PATH, n=20_000):
    rows = []
    with open(src, newline="") as f:
        for r in csv.reader(f):
            try:
                s, e = int(r[5]), int(r[6])
            except (IndexError, ValueError):
                continue
            if r[4] == "Terminated" and e > s > 0:
                rows.append((s, e - s))
    rows.sort()
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["start_time", "duration"]); w.writerows(rows[:n])
    print(f"wrote {min(n, len(rows))} rows to {dst}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--rebuild":
        rebuild(sys.argv[2])
    else:
        g, ty = _load()
        print("tasks", len(ty), "unit-mean gaps; class shares", np.bincount(ty) / len(ty))
        for e in (0, 10, 29):
            gg, tt = trace_window(e, 14.0)
            print(f"episode {e}: mean rate {1 / gg.mean():.2f} tasks/s, CV of gaps {gg.std() / gg.mean():.2f}, "
                  f"max tasks in 1 s {int(np.max(np.bincount(np.cumsum(np.r_[0, gg]).astype(int))))}")
