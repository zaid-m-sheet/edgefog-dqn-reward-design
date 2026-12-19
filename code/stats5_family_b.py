"""Family (b) of the statistics on locked test 2, main scenario: the DQN controls.
Five comparisons per (load, metric), Holm-adjusted together:
  DQN-Bal (0.5/0.5/1), DQN (0.9/0.1/1), DQN (0.7/0.3/3) and coarse-state DQN, each against
  DQN-Def (0.7/0.3/1); and DQN-AR against DQN-Bal.
Same two-level paired bootstrap as stats5.py (10,000 resamples, generator seed 2027).
Usage: python stats5_family_b.py final5_test_raw.csv controls5_test_raw.csv -> stats5_controls_family_b.csv
"""
import sys

import numpy as np
import pandas as pd

B, RNG = 10_000, np.random.default_rng(2027)
PROP = "Variant A: AW reward + DQN settings (proposed)"
DEF, BAL = "DQN", "DQN, weights 0.5/0.5/1"
PAIRS = [(BAL, DEF), ("DQN, weights 0.9/0.1/1", DEF), ("DQN, weights 0.7/0.3/3", DEF),
         ("DQN, coarse state", DEF), (PROP, BAL)]
METRICS = ["sla_violation_pct", "latency_ms", "p99_ms", "edge_energy_j_per_task", "goodput_tps", "sla_gas_emergency_pct"]

raw = pd.concat([pd.read_csv(f) for f in sys.argv[1:]], ignore_index=True)
raw = raw[raw.scenario == "main"]


def matrix(df, metric):
    return df.pivot_table(index="model", columns="episode", values=metric).sort_index(axis=1).to_numpy()


def boot(a, b):
    ne = a.shape[1]
    ep = RNG.integers(ne, size=(B, ne))
    sa = RNG.integers(a.shape[0], size=(B, a.shape[0]))
    sb = RNG.integers(b.shape[0], size=(B, b.shape[0]))
    ma = np.array([a[sa[k]][:, ep[k]].mean() for k in range(B)])
    mb = np.array([b[sb[k]][:, ep[k]].mean() for k in range(B)])
    return ma - mb


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(run, 1.0)
    return adj


rows = []
for ld in ["Light", "Medium", "Heavy"]:
    d = raw[raw.load == ld]
    for met in METRICS:
        fam = []
        for pa, pb in PAIRS:
            a, b = matrix(d[d.policy == pa], met), matrix(d[d.policy == pb], met)
            diff = boot(a, b)
            p = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
            fam.append(dict(load=ld, metric=met, a=pa, b=pb, diff=a.mean() - b.mean(),
                            lo=np.percentile(diff, 2.5), hi=np.percentile(diff, 97.5), p=p))
        for f, adj in zip(fam, holm([f["p"] for f in fam])):
            f["p_holm"] = adj
            rows.append(f)
    print(ld, "done", flush=True)
pd.DataFrame(rows).to_csv("stats5_controls_family_b.csv", index=False)
print("saved stats5_controls_family_b.csv")
