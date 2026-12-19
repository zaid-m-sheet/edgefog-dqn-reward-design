"""
Tabular Q-learning baseline (version 2). Same reward, same randomized loads
and the same number of training steps as DQN, so the comparison is fair.

python train_qlearning.py                 # 5 seeds, 200k steps each
"""
import argparse
import os

import numpy as np

from edge_fog_env import EdgeFogEnv

BINS = (0.02, 0.10)          # backlog thresholds (fraction of MAX_BACKLOG = 0.1 s, 0.5 s)


def discretize(obs):
    ttype = int(np.argmax(obs[:5]))
    def b(x):
        return 0 if x < BINS[0] else (1 if x < BINS[1] else 2)
    nodes = tuple(b(x) for x in obs[8:12])
    cloud_link = b(obs[14])
    return (ttype,) + nodes + (cloud_link,)


SHAPE = (5, 3, 3, 3, 3, 3, 4)


def train(seed, steps, tasks):
    rng = np.random.default_rng(seed)
    Q = np.zeros(SHAPE)
    env = EdgeFogEnv(tasks_per_episode=tasks, randomize_load=True)
    obs, _ = env.reset(seed=seed)
    alpha, gamma = 0.1, 0.95
    eps, eps_min = 1.0, 0.02
    decay = (eps_min / eps) ** (1.0 / (0.2 * steps))   # same 20% exploration schedule as DQN
    for _ in range(steps):
        s = discretize(obs)
        a = int(rng.integers(4)) if rng.random() < eps else int(np.argmax(Q[s]))
        obs2, r, done, _, _ = env.step(a)
        s2 = discretize(obs2)
        target = r if done else r + gamma * np.max(Q[s2])
        Q[s + (a,)] += alpha * (target - Q[s + (a,)])
        obs = obs2
        if done:
            obs, _ = env.reset(seed=int(rng.integers(1_000_000)))
        eps = max(eps_min, eps * decay)
    return Q


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--tasks", type=int, default=300)
    args = p.parse_args()
    os.makedirs("models", exist_ok=True)
    for seed in args.seeds:
        print(f"[qlearning] seed {seed}: training {args.steps} steps ...", flush=True)
        Q = train(seed, args.steps, args.tasks)
        np.save(os.path.join("models", f"qlearning_seed{seed}.npy"), Q)
        print(f"[qlearning] seed {seed}: saved models/qlearning_seed{seed}.npy", flush=True)
