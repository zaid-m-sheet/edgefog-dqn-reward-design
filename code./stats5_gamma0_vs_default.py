"""DQN, gamma = 0 against DQN-Def (both trained with the default reward), locked test set, main scenario.
Added 28 December 2026, after the locked results were known. Two-level paired bootstrap as in stats5.py
(10,000 resamples of trained models and then episodes, generator seed 2027); intervals are not adjusted.
Usage: python stats5_gamma0_vs_default.py ../results/final5_test_raw.csv ../results/stats5_gamma0_vs_default.csv
"""
import sys

import numpy as np
import pandas as pd

B, RNG = 10_000, np.random.default_rng(2027)
raw = pd.read_csv(sys.argv[1])
raw = raw[raw.scenario == "main"]


def matrix(policy, load, metric):
    d = raw[(raw.policy == policy) & (raw.load == load)]
    return d.pivot_table(index="model", columns="episode", values=metric).sort_index(axis=1).to_numpy()


rows = []
for load in ["Light", "Medium", "Heavy"]:
    for metric in ["sla_violation_pct", "edge_energy_j_per_task", "latency_ms"]:
        a, b = matrix("DQN, gamma = 0", load, metric), matrix("DQN", load, metric)
        ne = a.shape[1]
        ep = RNG.integers(ne, size=(B, ne))
        sa, sb = RNG.integers(a.shape[0], size=(B, a.shape[0])), RNG.integers(b.shape[0], size=(B, b.shape[0]))
        d = np.array([a[sa[k]][:, ep[k]].mean() - b[sb[k]][:, ep[k]].mean() for k in range(B)])
        rows.append(dict(load=load, metric=metric, diff=a.mean() - b.mean(), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                         p_unadjusted=min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
