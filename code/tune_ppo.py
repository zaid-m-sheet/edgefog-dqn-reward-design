"""
PPO hyper-parameter search on VALIDATION episodes, with the same budget and
protocol as tune_dqn.py (Reviewer 2, comment 4): 6 configurations
(learning rate {1e-4, 3e-4, 1e-3} x hidden layers {[64,64], [128,128]}), each trained
once for 100,000 steps with training seed 100 and scored on validation seeds
20000-20009 at the three loads (deterministic actions). Then 5 models (seeds 0-4,
200,000 steps) are trained with the best configuration and saved as ppo_tuned_seed*.zip.

python tune_ppo.py                       # search + final training
python tune_ppo.py --steps 2000 --final-steps 2000 --seeds 0 --models-dir models_smoke   # smoke test
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from edge_fog_env import EdgeFogEnv, LOADS

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=100_000)
p.add_argument("--final-steps", type=int, default=200_000)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
p.add_argument("--tasks", type=int, default=300)
p.add_argument("--models-dir", default="models")
p.add_argument("--logs-dir", default="logs")
args = p.parse_args()

GRID = {"learning_rate": [1e-4, 3e-4, 1e-3], "net_arch": [[64, 64], [128, 128]]}
VAL_SEED0, VAL_EPISODES = 20_000, 10


def make(lr, arch, env, seed):
    return PPO("MlpPolicy", env, learning_rate=lr, n_steps=2048, batch_size=64, n_epochs=10, gamma=0.95,
               gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
               policy_kwargs=dict(net_arch=dict(pi=list(arch), vf=list(arch))), seed=seed, verbose=0)


def val_cost(model):
    costs = []
    for load in LOADS:
        for e in range(VAL_EPISODES):
            env = EdgeFogEnv(args.tasks, load=load)
            obs, _ = env.reset(seed=VAL_SEED0 + e)
            done, total = False, 0.0
            while not done:
                a = int(model.predict(obs, deterministic=True)[0])
                obs, r, done, _, _ = env.step(a)
                total -= r
            costs.append(total)
    return float(np.mean(costs))


os.makedirs(args.models_dir, exist_ok=True)
results = []
for lr, arch in itertools.product(GRID["learning_rate"], GRID["net_arch"]):
    env = EdgeFogEnv(tasks_per_episode=args.tasks, randomize_load=True)
    env.reset(seed=100)
    model = make(lr, arch, env, 100)
    t0 = time.time()
    model.learn(total_timesteps=args.steps)
    c = val_cost(model)
    results.append({"config": {"learning_rate": lr, "net_arch": arch}, "validation_cost": c})
    print(f"PPO lr={lr} arch={arch} -> validation cost {c:.2f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
best = min(results, key=lambda r: r["validation_cost"])
with open(os.path.join(args.models_dir, "best_config_ppo.json"), "w") as f:
    json.dump({"config": best["config"], "validation_cost": best["validation_cost"], "all": results}, f, indent=1)
print("best PPO configuration:", best, flush=True)

lr, arch = best["config"]["learning_rate"], best["config"]["net_arch"]
for seed in args.seeds:
    log_dir = os.path.join(args.logs_dir, f"ppo_tuned_seed{seed}")
    os.makedirs(log_dir, exist_ok=True)
    env = Monitor(EdgeFogEnv(tasks_per_episode=args.tasks, randomize_load=True), filename=os.path.join(log_dir, "monitor"))
    env.reset(seed=seed)
    model = make(lr, arch, env, seed)
    t0 = time.time()
    model.learn(total_timesteps=args.final_steps, progress_bar=False)
    path = os.path.join(args.models_dir, f"ppo_tuned_seed{seed}")
    model.save(path)
    print(f"[ppo_tuned] seed {seed}: done in {(time.time() - t0) / 60:.1f} min, {model.num_timesteps} env steps -> {path}.zip",
          flush=True)
