"""
Night 3 (revision): train ONE model (one algorithm, one seed) with checkpoint
selection on the VALIDATION episodes. Called by run_night3.py; can also be run alone.

python train_night3.py --algo dqn --seed 0
python train_night3.py --algo dqn_mask --seed 3 --steps 4000 --eval-every 2000 --models-dir models_n3_smoke   # smoke

Protocol (fixed before running; see the revision-plan document):
  * every --eval-every steps (default 20,000) the current model is scored on the
    validation episodes (seeds 20000-20009 at Light, Medium and Heavy, deterministic
    actions). The final model is scored too. The model with the lowest validation
    cost is kept as <tag>_sel_seed<k>.zip; the final model is kept as <tag>_last_seed<k>.zip.
  * validation cost = mean over the 30 validation episodes of the episode sum of
    -reward under the FIXED-weight reward of the paper (w_L 0.7, w_E 0.3, beta 1),
    for every algorithm, including AW-DQN, so all are selected by the same criterion.
  * test episodes (seeds 10000-10029, 30000-30029, 40000-40029) are never used here.
  * hyper-parameters are unchanged: DQN and the masked DQN use Table 4
    (models/best_config.json); AW-DQN uses the settings of [24] (as train_variants.py);
    PPO uses the configuration chosen by tune_ppo.py (models/best_config_ppo.json).
  * selection_<tag>_seed<k>.json lists every checkpoint's validation cost and the step chosen;
    it is written last, so its presence means the job finished (used to resume).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

torch.set_num_threads(1)          # several jobs run side by side; one thread each

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from edge_fog_env import EdgeFogEnv, LOADS
from masked_dqn import MaskedDQN, MaskedDQNPolicy

p = argparse.ArgumentParser()
p.add_argument("--algo", required=True, choices=["dqn", "awdqn", "ppo_tuned", "dqn_mask", "dqn_g0", "dqn_coarse", "dqn_w55", "dqn_w91", "dqn_b3", "v_a", "v_b", "v_c"])
p.add_argument("--seed", type=int, required=True)
p.add_argument("--steps", type=int, default=200_000)
p.add_argument("--eval-every", type=int, default=20_000)
p.add_argument("--tasks", type=int, default=300)
p.add_argument("--models-dir", default="models_n3")
p.add_argument("--logs-dir", default="logs_n3")
args = p.parse_args()

VAL_SEED0, VAL_EPISODES = 20_000, 10
os.makedirs(args.models_dir, exist_ok=True)
TAG, seed = args.algo, args.seed
done_file = os.path.join(args.models_dir, f"selection_{TAG}_seed{seed}.json")
if os.path.exists(done_file):
    print(f"[{TAG}] seed {seed}: already finished ({done_file}) - skipped", flush=True)
    raise SystemExit(0)

with open("models/best_config.json") as f:
    BEST = json.load(f)["config"]
dqn_kw = dict(learning_rate=BEST["learning_rate"], buffer_size=100_000, learning_starts=5_000, batch_size=128,
              gamma=BEST["gamma"], train_freq=4, target_update_interval=2_000, exploration_fraction=0.2,
              exploration_initial_eps=1.0, exploration_final_eps=0.02,
              policy_kwargs=dict(net_arch=list(BEST["net_arch"])))
env_kw = dict(tasks_per_episode=args.tasks, randomize_load=True)


def val_cost(model):
    costs = []
    for load in LOADS:
        for e in range(VAL_EPISODES):
            env = EdgeFogEnv(args.tasks, load=load, obs_mode=env_kw.get("obs_mode", "full"))  # fixed-weight reward for all
            obs, _ = env.reset(seed=VAL_SEED0 + e)
            done, total = False, 0.0
            while not done:
                a = int(model.predict(obs, deterministic=True)[0])
                obs, r, done, _, _ = env.step(a)
                total -= r
            costs.append(total)
    return float(np.mean(costs))


class SelectOnValidation(BaseCallback):
    def __init__(self, every, best_path):
        super().__init__()
        self.every, self.best_path = every, best_path
        self.history, self.best = [], (math.inf, None)

    def check(self):
        c = val_cost(self.model)
        self.history.append({"step": int(self.model.num_timesteps), "validation_cost": c})
        if c < self.best[0]:
            self.best = (c, int(self.model.num_timesteps))
            self.model.save(self.best_path)
        print(f"[{TAG}] seed {seed}: step {self.model.num_timesteps:>7d} validation cost {c:8.2f} "
              f"(best {self.best[0]:.2f} at {self.best[1]})", flush=True)

    def _on_step(self):
        if self.model.num_timesteps % self.every == 0:
            self.check()
        return True


log_dir = os.path.join(args.logs_dir, f"{TAG}_seed{seed}")
os.makedirs(log_dir, exist_ok=True)
if TAG in ("awdqn", "v_b", "v_c"):
    eps_steps = math.log(0.01) / math.log(0.995)
    dqn_kw.update(learning_rate=1e-3, gamma=0.99, batch_size=64, buffer_size=50_000, learning_starts=64,
                  target_update_interval=1_000, exploration_final_eps=0.01,
                  exploration_fraction=eps_steps / args.steps, policy_kwargs=dict(net_arch=[256, 256]))
    if TAG != "v_b":                                  # v_b: fixed reward with the AW-DQN settings
        env_kw.update(reward_mode="aw")
    if TAG == "v_c":                                  # stage 5: peak boost 2.0 instead of 1.4
        import edge_fog_env as _E
        _E.AW_PEAK_BOOST = 2.0
VARIANT = {"v_a": ({}, {"reward_mode": "aw"}), "dqn_g0": ({"gamma": 0.0}, {}), "dqn_coarse": ({}, {"obs_mode": "coarse"}),
           "dqn_w55": ({}, {"reward_weights": (0.5, 0.5, 1.0)}), "dqn_w91": ({}, {"reward_weights": (0.9, 0.1, 1.0)}),
           "dqn_b3": ({}, {"reward_weights": (0.7, 0.3, 3.0)})}
if TAG in VARIANT:                                     # controls of the paper, same settings as train_variants.py
    dqn_kw.update(VARIANT[TAG][0]); env_kw.update(VARIANT[TAG][1])
env = Monitor(EdgeFogEnv(**env_kw), filename=os.path.join(log_dir, "monitor"))
env.reset(seed=seed)
if TAG in ("dqn", "awdqn", "v_b", "v_c") or TAG in VARIANT:
    model = DQN("MlpPolicy", env, seed=seed, verbose=0, **dqn_kw)
elif TAG == "dqn_mask":
    model = MaskedDQN(MaskedDQNPolicy, env, seed=seed, verbose=0, **dqn_kw)
else:
    with open("models/best_config_ppo.json") as f:
        cfg = json.load(f)["config"]
    arch = list(cfg["net_arch"])
    model = PPO("MlpPolicy", env, learning_rate=cfg["learning_rate"], n_steps=2048, batch_size=64, n_epochs=10,
                gamma=0.95, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                policy_kwargs=dict(net_arch=dict(pi=arch, vf=arch)), seed=seed, verbose=0)

best_path = os.path.join(args.models_dir, f"{TAG}_sel_seed{seed}")
cb = SelectOnValidation(args.eval_every, best_path)
t0 = time.time()
print(f"[{TAG}] seed {seed}: training {args.steps} steps ...", flush=True)
model.learn(total_timesteps=args.steps, callback=cb, progress_bar=False)
if not cb.history or cb.history[-1]["step"] != model.num_timesteps:
    cb.check()                                         # the final model is a candidate too
model.save(os.path.join(args.models_dir, f"{TAG}_last_seed{seed}"))
with open(done_file, "w") as f:
    json.dump({"algo": TAG, "seed": seed, "steps": int(model.num_timesteps), "eval_every": args.eval_every,
               "chosen_step": cb.best[1], "chosen_validation_cost": cb.best[0], "history": cb.history,
               "minutes": (time.time() - t0) / 60}, f, indent=1)
print(f"[{TAG}] seed {seed}: done in {(time.time() - t0) / 60:.1f} min, chose step {cb.best[1]} "
      f"(validation cost {cb.best[0]:.2f})", flush=True)
