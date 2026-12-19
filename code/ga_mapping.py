"""
Genetic Algorithm baseline (version 2).

The GA searches, for each workload level, the task-type -> node mapping
(5 genes, each in {0,1,2,3}) that minimises the same cost the DQN optimises
(the negative episode reward). Fitness is measured on VALIDATION episodes
(seeds 20000+), never on the test episodes used by evaluate_complete.py.
Because the search space is small (4^5 = 1024 mappings), the script also
checks the GA result against an exhaustive search and reports it.

python ga_mapping.py            # writes models/ga_mapping.json
"""
import itertools
import json
import os

import numpy as np

from edge_fog_env import EdgeFogEnv, LOADS, TASK_TYPES

VAL_SEED0, VAL_EPISODES, TASKS = 20_000, 5, 300
POP, GENS, P_MUT, ELITE = 24, 40, 0.2, 2


def cost(mapping, load):
    total = 0.0
    for e in range(VAL_EPISODES):
        env = EdgeFogEnv(TASKS, load=load)
        env.reset(seed=VAL_SEED0 + e)
        done = False
        while not done:
            _, r, done, _, _ = env.step(mapping[TASK_TYPES.index(env.task.ttype)])
            total -= r
    return total / VAL_EPISODES


def ga(load, seed=0):
    rng = np.random.default_rng(seed)
    cache = {}
    def fit(ind):
        k = tuple(int(x) for x in ind)
        if k not in cache:
            cache[k] = cost(k, load)
        return cache[k]
    pop = rng.integers(0, 4, size=(POP, 5))
    history = []
    for g in range(GENS):
        f = np.array([fit(i) for i in pop])
        order = np.argsort(f); pop, f = pop[order], f[order]
        history.append(float(f[0]))
        new = [pop[i].copy() for i in range(ELITE)]
        while len(new) < POP:
            a, b = [pop[min(rng.integers(POP, size=3))] for _ in range(2)]   # tournament of 3
            mask = rng.random(5) < 0.5
            child = np.where(mask, a, b)
            mut = rng.random(5) < P_MUT
            child[mut] = rng.integers(0, 4, size=mut.sum())
            new.append(child)
        pop = np.array(new)
    best = min(cache, key=cache.get)
    return list(best), cache[best], history, len(cache)


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    out = {}
    for load in LOADS:
        best, c, hist, n_eval = ga(load)
        exhaustive = min(itertools.product(range(4), repeat=5), key=lambda m: cost(m, load))
        ex_c = cost(exhaustive, load)
        out[load] = {"mapping": best, "cost": c, "evaluations": n_eval,
                     "exhaustive_mapping": list(exhaustive), "exhaustive_cost": ex_c,
                     "convergence": hist}
        print(f"{load}: GA mapping {best} cost {c:.1f} ({n_eval} evaluations) | "
              f"exhaustive optimum {list(exhaustive)} cost {ex_c:.1f}", flush=True)
    with open(os.path.join("models", "ga_mapping.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("saved models/ga_mapping.json")
