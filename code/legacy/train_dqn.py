"""
Train DQN schedulers (version 2).

Examples
--------
python train_dqn.py                      # main model, 5 seeds, 200k steps each
python train_dqn.py --shaping --seeds 0 1 2   # ablation: reward with type->node bonus
python train_dqn.py --seeds 0 --steps 20000   # quick smoke test

Training samples a new arrival rate for every episode (randomize_load=True),
so one model is trained for all three workload levels and then evaluated on
Light / Medium / Heavy separately.
"""
import argparse
import json
import os
import time

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from edge_fog_env import EdgeFogEnv

p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
p.add_argument("--steps", type=int, default=200_000)
p.add_argument("--tasks", type=int, default=300, help="tasks per episode")
p.add_argument("--shaping", action="store_true", help="ablation: add task-type bonus")
args = p.parse_args()

TAG = "dqn_shaping" if args.shaping else "dqn"

# Hyper-parameters: defaults, overridden by models/best_config.json (from tune_dqn.py)
CFG = {"learning_rate": 3e-4, "net_arch": [128, 128], "gamma": 0.95}
if os.path.exists("models/best_config.json"):
    with open("models/best_config.json") as f:
        CFG.update(json.load(f)["config"])
    print("Using tuned hyper-parameters:", CFG)
else:
    print("models/best_config.json not found - using defaults:", CFG)
os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)

for seed in args.seeds:
    log_dir = os.path.join("logs", f"{TAG}_seed{seed}")
    os.makedirs(log_dir, exist_ok=True)
    env = EdgeFogEnv(tasks_per_episode=args.tasks, randomize_load=True, shaping=args.shaping)
    env = Monitor(env, filename=os.path.join(log_dir, "monitor"))
    env.reset(seed=seed)

    model = DQN(
        "MlpPolicy", env,
        learning_rate=CFG["learning_rate"],
        buffer_size=100_000,
        learning_starts=5_000,
        batch_size=128,
        gamma=CFG["gamma"],
        train_freq=4,
        target_update_interval=2_000,
        exploration_fraction=0.2,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.02,
        policy_kwargs=dict(net_arch=list(CFG["net_arch"])),
        seed=seed,
        verbose=0,
    )
    t0 = time.time()
    print(f"[{TAG}] seed {seed}: training {args.steps} steps ...", flush=True)
    model.learn(total_timesteps=args.steps, progress_bar=False)
    path = os.path.join("models", f"{TAG}_seed{seed}")
    model.save(path)
    print(f"[{TAG}] seed {seed}: done in {(time.time() - t0) / 60:.1f} min -> {path}.zip", flush=True)
