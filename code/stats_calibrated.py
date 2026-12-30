"""Statistics of the calibrated scenario (see PROTOCOL_calibrated_2026-12-28.md).
python stats_calibrated.py calibrated/results/calibrated_raw.csv calibrated/results/calibrated_stats.csv"""
import sys

import numpy as np
import pandas as pd

BOOT, RNG = 10_000, np.random.default_rng(2028)
PAIRS = [("DQN, gamma = 0", "DQN-Def"), ("DQN-Bal", "DQN-Def"), ("DQN-AR", "DQN-Bal"), ("DQN-AR", "AW-DQN"), ("DQN-AR", "Backlog-aware greedy")]
METRICS = ["sla_violation_pct", "latency_ms", "edge_energy_j_per_task"]
raw = pd.read_csv(sys.argv[1])


def matrix(policy, load, metric):
    d = raw[(raw.policy == policy) & (raw.load == load)]
    return d.pivot_table(index="model", columns="episode", values=metric).sort_index(axis=1).to_numpy()


out = []
for load in ["Light", "Medium", "Heavy"]:
    for metric in METRICS:
        fam = []
        for x, y in PAIRS:
            a, b = matrix(x, load, metric), matrix(y, load, metric)
            ne = a.shape[1]
            ep = RNG.integers(ne, size=(BOOT, ne))
            sa, sb = (RNG.integers(m.shape[0], size=(BOOT, m.shape[0])) for m in (a, b))
            d = np.array([a[sa[k]][:, ep[k]].mean() - b[sb[k]][:, ep[k]].mean() for k in range(BOOT)])
            fam.append(dict(load=load, metric=metric, a=x, b=y, diff=a.mean() - b.mean(), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                            p=min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
        run = 0.0
        for r, f in enumerate(sorted(fam, key=lambda f: f["p"])):
            run = max(run, (len(fam) - r) * f["p"])
            f["p_holm"] = min(run, 1.0)
        out += fam
res = pd.DataFrame(out)
res.to_csv(sys.argv[2], index=False)
s = raw.groupby(["load", "policy", "model"])[METRICS + ["p99_ms", "sla_gas_emergency_pct"]].mean().groupby(["load", "policy"]).agg(["mean", "std"])
print(s.round(3).to_string())
print(res.round(4).to_string())
