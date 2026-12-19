"""
Tune the weight lambda of the backlog-aware greedy baseline on the VALIDATION
episodes (seeds 20000-20009, all three loads), with the same validation cost as
tune_dqn.py (sum of the per-task costs of the DQN reward). Test episodes
(10000-10029) are never used here.

python tune_heuristics.py      # about 2 minutes
"""
import json
import os

import numpy as np

from edge_fog_env import EdgeFogEnv, LOADS
from baselines import backlog_aware

GRID = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
VAL_SEED0, VAL_EPISODES, TASKS = 20_000, 10, 300


def val_cost(lam):
    costs = []
    for load in LOADS:
        for e in range(VAL_EPISODES):
            env = EdgeFogEnv(TASKS, load=load)
            env.reset(seed=VAL_SEED0 + e)
            done, total = False, 0.0
            while not done:
                _, r, done, _, _ = env.step(backlog_aware(env, {}, lam=lam))
                total -= r
            costs.append(total)
    return float(np.mean(costs))


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    res = []
    for lam in GRID:
        c = val_cost(lam)
        res.append({"lambda": lam, "validation_cost": c})
        print(f"lambda = {lam:5.2f} -> validation cost {c:.2f}", flush=True)
    best = min(res, key=lambda r: r["validation_cost"])
    with open("models/backlog_lambda.json", "w") as f:
        json.dump({"lambda": best["lambda"], "validation_cost": best["validation_cost"], "all": res}, f, indent=1)
    print("best:", best, "-> models/backlog_lambda.json")
