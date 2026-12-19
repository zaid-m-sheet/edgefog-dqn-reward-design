"""Multi-metric ranking on locked test 2, main scenario.
Each method gets a rank (1 = best, ties share the average rank) on six metrics at each of the
three loads, using its mean over trained models and episodes; the score is the mean of the 18
ranks. Done for the twelve methods of the pre-registered comparison and again with the four
DQN controls added. Non-dominated (Pareto) methods are listed per load.
Usage: python rank_methods.py final5_test_raw.csv controls5_test_raw.csv -> ranks_12.csv, ranks_16.csv, pareto.csv
"""
import sys

import pandas as pd

METRICS = ["sla_violation_pct", "latency_ms", "p99_ms", "edge_energy_j_per_task", "goodput_tps", "sla_gas_emergency_pct"]
HIGHER_BETTER = {"goodput_tps"}
CONTROLS = ["DQN, weights 0.5/0.5/1", "DQN, weights 0.9/0.1/1", "DQN, weights 0.7/0.3/3", "DQN, coarse state"]

raw = pd.concat([pd.read_csv(f) for f in sys.argv[1:]], ignore_index=True)
raw = raw[raw.scenario == "main"]
# mean over episodes per model, then over models (each trained model weighs the same)
means = raw.groupby(["load", "policy", "model"])[METRICS].mean().groupby(["load", "policy"]).mean()


def ranks(policies):
    m = means[means.index.get_level_values("policy").isin(policies)]
    out = {}
    for ld in ["Light", "Medium", "Heavy"]:
        x = m.loc[ld]
        for met in METRICS:
            out[(ld, met)] = x[met].rank(ascending=met not in HIGHER_BETTER, method="average")
    r = pd.DataFrame(out)
    r["mean_rank"] = r.mean(axis=1)
    return r.sort_values("mean_rank")


def pareto(policies):
    rows = []
    m = means[means.index.get_level_values("policy").isin(policies)]
    for ld in ["Light", "Medium", "Heavy"]:
        x = m.loc[ld].copy()
        x["goodput_tps"] = -x["goodput_tps"]             # all metrics: lower is better
        for p in x.index:
            dom = ((x <= x.loc[p]).all(axis=1) & (x < x.loc[p]).any(axis=1)).any()
            rows.append(dict(load=ld, policy=p, non_dominated=not dom))
    return pd.DataFrame(rows)


main12 = [p for p in raw.policy.unique() if p not in CONTROLS]
r12, r16 = ranks(main12), ranks(list(raw.policy.unique()))
r12.to_csv("ranks_12.csv"); r16.to_csv("ranks_16.csv"); pareto(main12).to_csv("pareto.csv", index=False)
print(r12["mean_rank"].round(2).to_string()); print(); print(r16["mean_rank"].round(2).to_string())
