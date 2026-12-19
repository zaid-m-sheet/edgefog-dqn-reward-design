"""
Night 3 evaluation: only the policies retrained in night 3 (models_n3/).
The non-learning policies, Q-learning, GA and the other DQN variants did not change,
so their rows in results_v3/raw_v3.csv are reused. Same scenarios, episodes, seeds
and columns as evaluate_v3.py, so the two CSV files can be stacked.

  * <tag>_sel  (checkpoint chosen on validation): every scenario
  * <tag>_last (final model, 10 seeds):           main scenario only (supplementary)

Resumable: a (scenario, load, policy, model) block already complete in the CSV is skipped.
Sleep guard: if one decision takes longer than 1 s (the computer was put to sleep
during the episode), that episode is run again so the decision-time figures stay valid.

python evaluate_night3.py
python evaluate_night3.py --episodes 1 --models-dir models_n3_smoke --out results_n3_smoke   # smoke
"""
import argparse
import csv
import glob
import os
import time

import numpy as np

from edge_fog_env import NODE_LIST, coarse_obs
from scenarios import SCENARIOS, restore
from stable_baselines3 import DQN, PPO
from masked_dqn import MaskedDQN

p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=30)
p.add_argument("--models-dir", default="models_n3")
p.add_argument("--out", default="results_n3")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
SEED0, SLEEP_NS = 10_000, 1_000_000_000

SPEC = [  # label, file tag, algorithm, scenarios
    ("DQN (proposed, val-selected)", "dqn_sel", DQN, "all"),
    ("DQN + deadline mask (val-selected)", "dqn_mask_sel", MaskedDQN, "all"),
    ("AW-DQN [24] (val-selected)", "awdqn_sel", DQN, "all"),
    ("PPO (tuned, val-selected)", "ppo_tuned_sel", PPO, "all"),
    ("DQN (proposed, last)", "dqn_last", DQN, "main"),
    ("DQN + deadline mask (last)", "dqn_mask_last", MaskedDQN, "main"),
    ("AW-DQN [24] (last)", "awdqn_last", DQN, "main"),
    ("PPO (tuned, last)", "ppo_tuned_last", PPO, "main"),
    # controls of the paper under the same protocol (as in evaluate_v3.py: gamma 0 and
    # coarse state in every scenario, reward-weight variants in the main scenario)
    ("DQN, gamma = 0 (val-selected)", "dqn_g0_sel", DQN, "all"),
    ("DQN, coarse state (val-selected)", "dqn_coarse_sel", DQN, "all"),
    ("DQN, w = (0.5, 0.5, 1) (val-selected)", "dqn_w55_sel", DQN, "main"),
    ("DQN, w = (0.9, 0.1, 1) (val-selected)", "dqn_w91_sel", DQN, "main"),
    ("DQN, w = (0.7, 0.3, 3) (val-selected)", "dqn_b3_sel", DQN, "main"),
]
COARSE = {"dqn_coarse_sel"}
models = {}
for label, tag, algo, where in SPEC:
    files = sorted(glob.glob(os.path.join(args.models_dir, f"{tag}_seed*.zip")))
    if not files:
        print(f"WARNING: no {tag}_seed*.zip in {args.models_dir} - {label} skipped", flush=True)
        continue
    models[label] = [(os.path.basename(f), algo.load(f, device="cpu"), tag in COARSE) for f in files]
    print(f"loaded {len(files)} x {label}", flush=True)

raw_path = os.path.join(args.out, "raw_n3.csv")
done, header = {}, None
if os.path.exists(raw_path):
    with open(raw_path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd, None)
        for r in rd:
            k = tuple(r[:4])
            done[k] = done.get(k, 0) + 1
fout = open(raw_path, "a", newline="")
writer = csv.writer(fout)
METRICS = header[5:] if header else None


def run_episode(model, coarse, build, load, e):
    for attempt in range(3):
        env = build(load, e)
        obs, _ = env.reset(seed=SEED0 + e)
        done_, info, dts = False, {}, []
        while not done_:
            t0 = time.perf_counter_ns()
            o = env._obs()
            a = int(model.predict(coarse_obs(o) if coarse else o, deterministic=True)[0])
            dts.append(time.perf_counter_ns() - t0)
            _, _, done_, _, info = env.step(a)
        restore()
        if max(dts) < SLEEP_NS:
            return env, info, dts
        print(f"    episode {e}: one decision took {max(dts) / 1e9:.1f} s (sleep?) - repeated", flush=True)
    return env, info, dts


t_start = time.time()
for sc, (loads, n_tasks, build) in SCENARIOS.items():
    for load in loads:
        for label, tag, algo, where in SPEC:
            if label not in models or (where == "main" and sc != "main"):
                continue
            per = []
            for model_id, model, coarse in models[label]:
                if done.get((sc, load, label, model_id), 0) >= args.episodes:
                    continue
                rows = []
                for e in range(args.episodes):
                    env, info, dts = run_episode(model, coarse, build, load, e)
                    if hasattr(env, "records") and sc.startswith("dyn_"):
                        win = env.records[100:200]
                        info["window_sla_pct"] = float(np.mean([x[4] for x in win]) * 100)
                        info["window_latency_ms"] = float(np.mean([x[2] for x in win]) * 1000)
                    share = info.pop("action_share")
                    info.update({f"share_{n}": float(s) for n, s in zip(NODE_LIST, share)})
                    info["decision_us_mean"] = float(np.mean(dts) / 1000)
                    info["decision_us_p99"] = float(np.percentile(dts, 99) / 1000)
                    if METRICS is None:
                        METRICS = sorted(k for k in info if k not in ("window_sla_pct", "window_latency_ms")) \
                                  + ["window_sla_pct", "window_latency_ms"]
                        writer.writerow(["scenario", "load", "policy", "model", "episode"] + METRICS)
                    rows.append([sc, load, label, model_id, e] + [f"{info.get(k, float('nan')):.6f}" for k in METRICS])
                    per.append(info["sla_violation_pct"])
                writer.writerows(rows)                 # a block is written only when complete
                fout.flush()
            if per:
                print(f"  {sc:16s} {load:6s} {label:36s} SLA {np.mean(per):6.2f}%   "
                      f"[{(time.time() - t_start) / 60:.1f} min]", flush=True)
fout.close()
print(f"\nDone in {(time.time() - t_start) / 60:.1f} min -> {raw_path}", flush=True)
