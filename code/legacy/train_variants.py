"""
Train the DQN control variants and the AW-DQN comparator (version 3, revision).

python train_variants.py --variant awdqn          # AW-DQN [24], adaptive-weight reward
python train_variants.py --variant g0             # DQN with discount factor 0 (myopic)
python train_variants.py --variant coarse         # DQN on the coarse Q-learning state
python train_variants.py --variant w55            # reward weights w_L=0.5, w_E=0.5, beta=1
python train_variants.py --variant w91            # reward weights w_L=0.9, w_E=0.1, beta=1
python train_variants.py --variant b3             # reward weights w_L=0.7, w_E=0.3, beta=3
options: --seeds 0 1 2 3 4 --steps 200000 --models-dir models --logs-dir logs

All variants use the same environment, training loads (6-23 tasks/s), episode
length (300 tasks), number of steps (200,000) and seeds (0-4) as the proposed DQN.
Except where a variant changes it, the DQN settings are those of Table 4
(models/best_config.json). AW-DQN uses the settings published in [24]
(config.yaml of github.com/PadalaSravan14/drl_edge_cloud_scheduler): learning rate
1e-3, gamma 0.99, batch 64, replay buffer 50,000, target update 1,000 steps,
two hidden layers of 256 units, epsilon 1.0 -> 0.01 with a per-step decay of 0.995
(about 920 steps), and learning from 64 stored transitions. The update frequency is
not given in [24]; every 4 steps is used, as for the proposed DQN.
"""
import argparse
import json
import math
import os
import time

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from edge_fog_env import EdgeFogEnv

p = argparse.ArgumentParser()
p.add_argument("--variant", required=True, choices=["awdqn", "g0", "coarse", "w55", "w91", "b3"])
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
p.add_argument("--steps", type=int, default=200_000)
p.add_argument("--tasks", type=int, default=300)
p.add_argument("--models-dir", default="models")
p.add_argument("--logs-dir", default="logs")
args = p.parse_args()

with open("models/best_config.json") as f:
    BEST = json.load(f)["config"]          # lr 1e-3, [64, 64], gamma 0.95

dqn_kw = dict(learning_rate=BEST["learning_rate"], buffer_size=100_000, learning_starts=5_000, batch_size=128,
              gamma=BEST["gamma"], train_freq=4, target_update_interval=2_000, exploration_fraction=0.2,
              exploration_initial_eps=1.0, exploration_final_eps=0.02,
              policy_kwargs=dict(net_arch=list(BEST["net_arch"])))
env_kw = dict(tasks_per_episode=args.tasks, randomize_load=True)
v = args.variant
if v == "awdqn":
    eps_steps = math.log(0.01) / math.log(0.995)            # ~919 steps to reach 0.01
    dqn_kw.update(learning_rate=1e-3, gamma=0.99, batch_size=64, buffer_size=50_000, learning_starts=64,
                  target_update_interval=1_000, exploration_final_eps=0.01,
                  exploration_fraction=eps_steps / args.steps, policy_kwargs=dict(net_arch=[256, 256]))
    env_kw.update(reward_mode="aw")
elif v == "g0":
    dqn_kw.update(gamma=0.0)
elif v == "coarse":
    env_kw.update(obs_mode="coarse")
elif v == "w55":
    env_kw.update(reward_weights=(0.5, 0.5, 1.0))
elif v == "w91":
    env_kw.update(reward_weights=(0.9, 0.1, 1.0))
elif v == "b3":
    env_kw.update(reward_weights=(0.7, 0.3, 3.0))
TAG = "awdqn" if v == "awdqn" else f"dqn_{v}"

os.makedirs(args.models_dir, exist_ok=True)
os.makedirs(args.logs_dir, exist_ok=True)
print(f"[{TAG}] env {env_kw}", flush=True)
print(f"[{TAG}] dqn {dqn_kw}", flush=True)
for seed in args.seeds:
    log_dir = os.path.join(args.logs_dir, f"{TAG}_seed{seed}")
    os.makedirs(log_dir, exist_ok=True)
    env = Monitor(EdgeFogEnv(**env_kw), filename=os.path.join(log_dir, "monitor"))
    env.reset(seed=seed)
    model = DQN("MlpPolicy", env, seed=seed, verbose=0, **dqn_kw)
    t0 = time.time()
    print(f"[{TAG}] seed {seed}: training {args.steps} steps ...", flush=True)
    model.learn(total_timesteps=args.steps, progress_bar=False)
    path = os.path.join(args.models_dir, f"{TAG}_seed{seed}")
    model.save(path)
    print(f"[{TAG}] seed {seed}: done in {(time.time() - t0) / 60:.1f} min, "
          f"{model.num_timesteps} env steps -> {path}.zip", flush=True)
