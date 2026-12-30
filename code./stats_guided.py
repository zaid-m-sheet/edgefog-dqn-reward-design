"""Statistics of PROTOCOL_guided_2026-12-29.md. python stats_guided.py guided/results"""
import sys

import numpy as np
import pandas as pd

BOOT, RNG = 10_000, np.random.default_rng(2029)
d = pd.concat([pd.read_csv(f"{sys.argv[1]}/guided_raw_{s}.csv") for s in ("main", "cal")])
CELLS = [(s, l) for s in ("main", "cal") for l in ("Light", "Medium", "Heavy")]


def cube(policy, metric):
    """settings x models x episodes; models of the two simulators are paired by training seed only for storage, resampled separately"""
    return [d[(d.sim == s) & (d.load == l) & (d.policy == policy)].pivot_table(index="model", columns="episode", values=metric).to_numpy() for s, l in CELLS]


def boot(x, y):
    """Models are resampled per simulator (same draw for its three loads), episodes per simulator and shared by both methods."""
    out = np.zeros(BOOT)
    for k in (0, 3):
        ne = x[k].shape[1]
        ep = RNG.integers(ne, size=(BOOT, ne))
        sx, sy = RNG.integers(x[k].shape[0], size=(BOOT, x[k].shape[0])), RNG.integers(y[k].shape[0], size=(BOOT, y[k].shape[0]))
        for c in range(k, k + 3):
            out += [x[c][sx[b]][:, ep[b]].mean() - y[c][sy[b]][:, ep[b]].mean() for b in range(BOOT)]
    return out / 6


G = cube("Guided DQN", "sla_violation_pct")
fam = []
for q in [p for p in d.policy.unique() if p != "Guided DQN"]:
    y = cube(q, "sla_violation_pct")
    b = boot(G, y)
    fam.append(dict(method=q, diff=np.mean([a.mean() - c.mean() for a, c in zip(G, y)]), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5),
                    p=min(1, 2 * min((b <= 0).mean(), (b >= 0).mean()))))
run = 0
for r, f in enumerate(sorted(fam, key=lambda f: f["p"])):
    run = max(run, (len(fam) - r) * f["p"])
    f["p_holm"] = min(run, 1)
pd.DataFrame(fam).to_csv(f"{sys.argv[1]}/guided_stats.csv", index=False)
print(pd.DataFrame(fam).round(4).to_string())
for m in ("sla_violation_pct", "latency_ms", "edge_energy_j_per_task", "sla_gas_emergency_pct", "p99_ms"):
    t = d.groupby(["policy", "sim", "load"])[m].mean().unstack([1, 2])[CELLS]
    t["mean"] = t.mean(axis=1)
    print("\n" + m + "\n" + t.sort_values("mean").round(3).to_string())
s = d.groupby(["policy", "sim", "load", "model"]).sla_violation_pct.mean().groupby(["policy", "sim", "load"]).std().unstack([1, 2])[CELLS]
print("\nSD over training seeds\n" + s.round(2).to_string())
