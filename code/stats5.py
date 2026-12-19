"""Statistics on the locked test 2 (seeds 40000-40029), main scenario.
* two-level paired bootstrap (training seeds, then episodes; episodes shared between the two methods)
  of proposed minus other, 10,000 resamples, 95% percentile interval, two-sided bootstrap p,
  Holm correction within each family = (load, metric) over the comparisons proposed vs each other method
* Friedman test on episode blocks (episode value = mean over the trained models), Kendall's W
* TOST for SLA violation, margin +/-0.5 pp, on the bootstrap distribution (90% interval inside the margin)
Usage: python stats5.py raw.csv [raw_controls.csv ...] -> stats5_bootstrap.csv, stats5_friedman.csv, stats5_tost.csv
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

B, RNG = 10_000, np.random.default_rng(2027)
PROP = "Variant A: AW reward + DQN settings (proposed)"
METRICS = ["sla_violation_pct", "latency_ms", "p99_ms", "edge_energy_j_per_task", "goodput_tps", "sla_gas_emergency_pct"]
HIGHER_BETTER = {"goodput_tps"}

raw = pd.concat([pd.read_csv(f) for f in sys.argv[1:]], ignore_index=True)
raw = raw[raw.scenario == "main"]


def matrix(df, metric):
    """models x episodes array of one policy."""
    return df.pivot_table(index="model", columns="episode", values=metric).sort_index(axis=1).to_numpy()


def boot(a, b):
    """a, b: models x episodes. Returns resampled mean(a) - mean(b)."""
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


rows, frows, trows = [], [], []
for ld in ["Light", "Medium", "Heavy"]:
    d = raw[raw.load == ld]
    others = [p for p in d.policy.unique() if p != PROP]
    for met in METRICS:
        a = matrix(d[d.policy == PROP], met)
        fam = []
        for o in others:
            b = matrix(d[d.policy == o], met)
            diff = boot(a, b)
            p = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
            fam.append(dict(load=ld, metric=met, vs=o, diff=a.mean() - b.mean(), lo=np.percentile(diff, 2.5),
                            hi=np.percentile(diff, 97.5), p_boot=p, sd_seeds_other=b.mean(axis=1).std(ddof=1) if b.shape[0] > 1 else 0.0))
            if met == "sla_violation_pct":
                lo90, hi90 = np.percentile(diff, [5, 95])
                trows.append(dict(load=ld, vs=o, diff=a.mean() - b.mean(), lo90=lo90, hi90=hi90,
                                  equivalent_0p5=bool(lo90 > -0.5 and hi90 < 0.5)))
        adj = holm([f["p_boot"] for f in fam])
        for f, pa in zip(fam, adj):
            better = (f["diff"] > 0) if met in HIGHER_BETTER else (f["diff"] < 0)
            f["p_holm"] = pa
            f["verdict"] = ("proposed better" if better else "proposed worse") if pa < 0.05 else "not significant"
            rows.append(f)
        # Friedman over all policies, blocks = episodes
        pols = sorted(d.policy.unique())
        X = np.column_stack([matrix(d[d.policy == p], met).mean(axis=0) for p in pols])
        chi, pf = stats.friedmanchisquare(*X.T)
        W = chi / (X.shape[0] * (X.shape[1] - 1))
        frows.append(dict(load=ld, metric=met, n_policies=len(pols), n_blocks=X.shape[0], chi2=chi, p=pf, kendall_W=W))
    print(ld, "done", flush=True)

pd.DataFrame(rows).to_csv("stats5_bootstrap.csv", index=False)
pd.DataFrame(frows).to_csv("stats5_friedman.csv", index=False)
pd.DataFrame(trows).to_csv("stats5_tost.csv", index=False)
print("saved")
