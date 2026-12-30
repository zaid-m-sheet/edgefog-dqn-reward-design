"""Locked test of PROTOCOL_guided_2026-12-29.md (episodes 90000-90029), one simulator per call.
python evaluate_guided.py main <folder of the main models> guided/models guided/results"""
import csv
import glob
import os
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch
from stable_baselines3 import DQN

from guided_core import GuidedPolicy, make_env_class

torch.set_num_threads(1)
sim, old, new, out = sys.argv[1:5]
Env, E = make_env_class(sim)
import baselines as B

if sim == "cal":
    from calib_env import backlog_aware
else:
    from baselines import backlog_aware
seed0, n = (int(v) for v in os.environ.get("EPISODES", "90000,30").split(","))
methods = {}
for name, v in {"Guided DQN": "guided", "Ablation: features": "features", "Ablation: features, lr": "features_lr", "Ablation: cost prior": "costprior"}.items():
    ms = []
    for f in sorted(glob.glob(f"{new}/{sim}_{v}_seed*.pt")):
        m = DQN(GuidedPolicy, Env(300), buffer_size=10, policy_kwargs=dict(net_arch=[64, 64], kappa={"guided": 8.0, "costprior": 0.0}.get(v)))
        m.policy.load_state_dict(torch.load(f))
        ms.append((os.path.basename(f), m))
    methods[name] = (Env, ms)
for name, t in {"DQN-Def": "dqn", "DQN-Bal": "dqn_w55", "DQN-AR": "v_a", "AW-DQN": "awdqn", "DQN, gamma = 0": "dqn_g0"}.items():
    methods[name] = (E.EdgeFogEnv, [(os.path.basename(f), DQN.load(f, device="cpu")) for f in sorted(glob.glob(f"{old}/{t}_sel_seed*.zip"))])
for name, (_, ms) in methods.items():
    if len(ms) != int(os.environ.get("EXPECT", 10)):
        sys.exit(f"{name}: {len(ms)} models")
rules = {"Backlog-aware greedy": backlog_aware, "Deadline-feasible min-energy": B.deadline_feasible, "Greedy cost": B.greedy_cost, "Greedy EFT": B.greedy_eft}
rows = []
for load in E.LOADS:
    for name in [*methods, *rules]:
        C, ms = methods.get(name, (E.EdgeFogEnv, [("rule", None)]))
        for mid, m in ms:
            for e in range(n):
                env = C(300, load=load)
                o, _ = env.reset(seed=seed0 + e)
                done = False
                while not done:
                    act = rules[name](env, {}) if m is None else int(m.predict(o, deterministic=True)[0])
                    o, _, done, _, i = env.step(act)
                i.pop("action_share")
                rows.append(dict(sim=sim, load=load, policy=name, model=mid, episode=e, **i))
os.makedirs(out, exist_ok=True)
with open(f"{out}/guided_raw_{sim}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
