"""Evaluation of the calibrated scenario on new locked episodes (seeds 50000-50029), once per method.
python evaluate_calibrated.py --out calibrated/results"""
import argparse
import csv
import glob
import os
import re

import numpy as np
import torch

import calib_env as C
import baselines as B
import edge_fog_env as E
from stable_baselines3 import DQN

torch.set_num_threads(1)
p = argparse.ArgumentParser()
p.add_argument("--models-dir", default="calibrated/models")
p.add_argument("--out", default="calibrated/results")
p.add_argument("--seed0", type=int, default=50_000)
p.add_argument("--episodes", type=int, default=30)
p.add_argument("--expect", type=int, default=10, help="trained models per method")
a = p.parse_args()
TAGS = {"DQN-Def": "dqn", "DQN-Bal": "dqn_w55", "DQN-AR": "v_a", "AW-DQN": "awdqn", "DQN, gamma = 0": "dqn_g0"}
RULES = {"Backlog-aware greedy": C.backlog_aware, "Deadline-feasible min-energy": B.deadline_feasible, "Greedy cost": B.greedy_cost,
         "Greedy EFT": B.greedy_eft, "Static type rule": B.static_type_rule}
pol = {}
for name, tag in TAGS.items():
    f = sorted(glob.glob(f"{a.models_dir}/{tag}_sel_seed*.zip"), key=lambda x: int(re.findall(r"seed(\d+)", x)[0]))
    if len(f) != a.expect:
        raise SystemExit(f"{name}: {len(f)} models found, {a.expect} expected")
    pol[name] = [(os.path.basename(x), DQN.load(x, device="cpu")) for x in f]
os.makedirs(a.out, exist_ok=True)
rows = []
for load, rate in E.LOADS.items():
    for name in [*pol, *RULES]:
        for mid, m in pol.get(name, [("rule", None)]):
            for e in range(a.episodes):
                env = E.EdgeFogEnv(300, load=load)
                obs, _ = env.reset(seed=a.seed0 + e)
                done, info = False, {}
                while not done:
                    act = RULES[name](env, {}) if m is None else int(m.predict(obs, deterministic=True)[0])
                    obs, _, done, _, info = env.step(act)
                share = info.pop("action_share")
                info.update({f"share_{n}": float(s) for n, s in zip(E.NODE_LIST, share)})
                rows.append(dict(scenario="calibrated", load=load, rate=rate, policy=name, model=mid, episode=e, **info))
        r = [x for x in rows if x["load"] == load and x["policy"] == name]
        print(f"{load:7s} {name:30s} SLA {np.mean([x['sla_violation_pct'] for x in r]):6.2f} %  latency {np.mean([x['latency_ms'] for x in r]):8.1f} ms  "
              f"edge energy {np.mean([x['edge_energy_j_per_task'] for x in r]):.3f} J", flush=True)
with open(os.path.join(a.out, "calibrated_raw.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("saved", os.path.join(a.out, "calibrated_raw.csv"))
