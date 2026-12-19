"""
Evaluation for the revision (version 3). Runs every policy on every scenario of
scenarios.py and writes ONE ROW PER (scenario, load, policy, trained model, episode),
so the statistics can use both the episode pairing and the training-seed variation.
The statistics themselves are computed afterwards from results_v3/raw_v3.csv.

python evaluate_v3.py                         # everything (about 2-3 hours)
python evaluate_v3.py --episodes 2 --models-dirs models models_smoke --out results_smoke   # smoke test

Decision time = wall-clock time of one scheduling decision, including building
the state (feature construction) and, for learned policies, the network forward
pass (time.perf_counter_ns around the policy call).
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np

import edge_fog_env as E
from edge_fog_env import TASK_TYPES, NODE_LIST, coarse_obs, estimate
from baselines import HEURISTICS, NEW_HEURISTICS
from scenarios import SCENARIOS, restore, event_trace
from train_qlearning import discretize

p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=30)
p.add_argument("--models-dirs", nargs="+", default=["models"])
p.add_argument("--out", default="results_v3")
p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
SEED0 = 10_000

from stable_baselines3 import DQN, PPO

LEARNED_SPEC = [  # label, file tag, algorithm, observation
    ("DQN (proposed)", "dqn", DQN, "full"),
    ("PPO (tuned)", "ppo_tuned", PPO, "full"),
    ("PPO (default)", "ppo", PPO, "full"),
    ("AW-DQN [24]", "awdqn", DQN, "full"),
    ("DQN, gamma = 0", "dqn_g0", DQN, "full"),
    ("DQN, coarse state", "dqn_coarse", DQN, "coarse"),
    ("DQN + type shaping (ablation)", "dqn_shaping", DQN, "full"),
    ("DQN, w = (0.5, 0.5, 1)", "dqn_w55", DQN, "full"),
    ("DQN, w = (0.9, 0.1, 1)", "dqn_w91", DQN, "full"),
    ("DQN, w = (0.7, 0.3, 3)", "dqn_b3", DQN, "full"),
]


def sb3_policy(model, obs_mode):
    if obs_mode == "coarse":
        return lambda env, st: int(model.predict(coarse_obs(env._obs()), deterministic=True)[0])
    return lambda env, st: int(model.predict(env._obs(), deterministic=True)[0])


learned = {}
for label, tag, algo, obs_mode in LEARNED_SPEC:
    files = []
    for d in args.models_dirs:
        files += sorted(glob.glob(os.path.join(d, f"{tag}_seed*.zip")))
    if files:
        learned[label] = [(os.path.basename(f), sb3_policy(algo.load(f, device="cpu"), obs_mode)) for f in files]
        print(f"loaded {len(files)} x {label}", flush=True)
    else:
        print(f"WARNING: no {tag}_seed*.zip found - {label} skipped", flush=True)
q_files = sorted(glob.glob("models/qlearning_seed*.npy"))
learned["Q-learning (tabular)"] = [(os.path.basename(f), (lambda Q: (lambda env, st: int(np.argmax(Q[discretize(env._obs())]))))(np.load(f)))
                                   for f in q_files]

with open("models/ga_mapping.json") as f:
    GA_MAP = {k: v["mapping"] for k, v in json.load(f).items()}


def ga_for(load):
    mp = GA_MAP.get(load, GA_MAP["Medium"])
    return lambda env, st: mp[TASK_TYPES.index(env.task.ttype)]


def greedy_cost_w(wl, we, beta):
    def pol(env, st):
        t = env.task
        c = []
        for n in NODE_LIST:
            lat, ene, *_ = estimate(t, n, env.now, env.node_free, env.link_free)
            c.append(wl * min(lat / t.sla, 10.0) + we * min(ene / E.E_REF, 10.0) + (beta if lat > t.sla else 0.0))
        return int(np.argmin(c))
    return pol


GA = "Genetic Algorithm (static mapping)"
HEUR = dict(HEURISTICS); HEUR.update(NEW_HEURISTICS)
HEUR_W = {"Greedy cost, w = (0.5, 0.5, 1)": greedy_cost_w(0.5, 0.5, 1.0),
          "Greedy cost, w = (0.9, 0.1, 1)": greedy_cost_w(0.9, 0.1, 1.0),
          "Greedy cost, w = (0.7, 0.3, 3)": greedy_cost_w(0.7, 0.3, 3.0)}
CORE = ["DQN (proposed)", "PPO (tuned)", "PPO (default)", "AW-DQN [24]", "DQN, gamma = 0", "DQN, coarse state",
        "Q-learning (tabular)", GA, "Greedy cost", "Greedy EFT", "Deadline-feasible min-energy",
        "Backlog-aware greedy", "Static type rule"]
ALL = [l for l, *_ in LEARNED_SPEC] + ["Q-learning (tabular)", GA] + list(HEUR) + list(HEUR_W)


def variants(name, load):
    if name in learned:
        return learned[name]
    if name == GA:
        return [("ga", ga_for(load))]
    if name in HEUR:
        return [("rule", HEUR[name])]
    if name in HEUR_W:
        return [("rule", HEUR_W[name])]
    return []


METRICS = None
raw_path = os.path.join(args.out, "raw_v3.csv")
fout = open(raw_path, "w", newline="")
writer = None
t_start = time.time()
for sc in args.scenarios:
    loads, n_tasks, build = SCENARIOS[sc]
    names = ALL if sc == "main" else CORE
    for load in loads:
        print(f"\n=== {sc} / {load} ===", flush=True)
        for name in names:
            vs = variants(name, load)
            if not vs:
                continue
            per_model = []
            for model_id, pol in vs:
                for e in range(args.episodes):
                    env = build(load, e)
                    env.reset(seed=SEED0 + e)
                    st, done, info, dts = {"seed": SEED0 + e}, False, {}, []
                    while not done:
                        t0 = time.perf_counter_ns()
                        a = pol(env, st)
                        dts.append(time.perf_counter_ns() - t0)
                        _, _, done, _, info = env.step(a)
                    restore()
                    if hasattr(env, "records") and sc.startswith("dyn_"):
                        win = env.records[100:200]
                        info["window_sla_pct"] = float(np.mean([x[4] for x in win]) * 100)
                        info["window_latency_ms"] = float(np.mean([x[2] for x in win]) * 1000)
                    share = info.pop("action_share")
                    info.update({f"share_{n}": float(s) for n, s in zip(NODE_LIST, share)})
                    info["decision_us_mean"] = float(np.mean(dts) / 1000)
                    info["decision_us_p99"] = float(np.percentile(dts, 99) / 1000)
                    if writer is None:
                        METRICS = sorted(k for k in info if k not in ("window_sla_pct", "window_latency_ms")) \
                                  + ["window_sla_pct", "window_latency_ms"]
                        writer = csv.writer(fout)
                        writer.writerow(["scenario", "load", "policy", "model", "episode"] + METRICS)
                    writer.writerow([sc, load, name, model_id, e] + [f"{info.get(k, float('nan')):.6f}" for k in METRICS])
                    per_model.append((info["latency_ms"], info["sla_violation_pct"], info["edge_energy_j_per_task"]))
            fout.flush()
            m = np.mean(per_model, axis=0)
            print(f"  {name:34s} lat {m[0]:9.1f} ms | SLA {m[1]:6.2f}% | edgeE {m[2]:.3f} J   "
                  f"[{(time.time() - t_start) / 60:.1f} min]", flush=True)
fout.close()

# event trace across the WAN-degradation boundaries (Reviewer 1, comment 2)
if "DQN (proposed)" in learned:
    event_trace(learned["DQN (proposed)"][0][1], os.path.join(args.out, "event_trace_wan_dqn_seed0.csv"))
event_trace(HEURISTICS["Greedy cost"], os.path.join(args.out, "event_trace_wan_greedy_cost.csv"))
event_trace(HEURISTICS["Greedy cost"], os.path.join(args.out, "event_trace_fog_greedy_cost.csv"), scenario="Fog CPU contention")
print(f"\nDone in {(time.time() - t_start) / 60:.1f} min -> {raw_path}", flush=True)
