"""Copy of guided_dqn.py with a free backlog price (PROTOCOL_guided_kappa_2026-12-29.md). Guided DQN: a backlog-aware rule gives the initial Q-values and a network learns corrections (see PROTOCOL_guided_2026-12-29.md).
python guided_dqn.py --sim main --variant guided --seed 0 --out guided/models"""
import argparse
import json
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("--sim", choices=["main", "cal"], required=True)
p.add_argument("--variant", choices=["guided", "features", "features_lr", "costprior"], required=True)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--steps", type=int, default=200_000)
p.add_argument("--out", default="guided/kappa_models")
p.add_argument("--kappa", type=float, required=True)
a = p.parse_args()
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from guided_core import GuidedPolicy, make_env_class

torch.set_num_threads(1)
Env, E = make_env_class(a.sim)
path = f"{a.out}/{a.sim}_kappa{a.kappa:g}_seed{a.seed}"
if os.path.exists(path + ".pt"):
    sys.exit(0)
os.makedirs(a.out, exist_ok=True)
prior = a.variant in ("guided", "costprior")
env = Env(300, randomize_load=True)
env.reset(seed=a.seed)
m = DQN(GuidedPolicy, env, seed=a.seed, learning_rate=1e-3 if a.variant == "features" else 3e-4, buffer_size=100_000, learning_starts=5_000,
        batch_size=128, gamma=0.95, train_freq=4, target_update_interval=2_000, exploration_fraction=0.2,
        exploration_initial_eps=0.1 if prior else 1.0, exploration_final_eps=0.02,
        policy_kwargs=dict(net_arch=[64, 64], kappa=a.kappa))
hist, best = [], [1e9, None, None]


def check(step):
    cost = []
    for load in E.LOADS:
        for e in range(10):
            v = Env(300, load=load)
            o, _ = v.reset(seed=20_000 + e)
            done, total = False, 0.0
            while not done:
                o, r, done, _, _ = v.step(int(m.predict(o, deterministic=True)[0]))
                total -= r
            cost.append(total)
    c = float(np.mean(cost))
    hist.append((step, c))
    if c < best[0]:
        best[:] = [c, step, {k: w.clone() for k, w in m.policy.state_dict().items()}]


class Check(BaseCallback):
    def _on_step(self):
        if self.model.num_timesteps % (a.steps // 10) == 0:
            check(self.model.num_timesteps)
        return True


if prior:
    check(0)
m.learn(a.steps, callback=Check())
json.dump(dict(vars(a), chosen_step=best[1], validation_cost=best[0], history=hist), open(path + ".json", "w"))
torch.save(best[2], path + ".pt")
