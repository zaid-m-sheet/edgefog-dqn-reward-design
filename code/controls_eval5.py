"""Locked test 2 for the four DQN controls (protocol PROTOCOL_controls_2026-12-19.md): same seeds,
jitter and scenarios as final_eval5.py. Writes results_controls5/raw.csv."""
import csv, json, glob, os, time
import numpy as np
import edge_fog_env as E
from edge_fog_env import TASK_TYPES, NODE_LIST
from baselines import HEURISTICS, NEW_HEURISTICS
from scenarios import SCENARIOS, restore
from train_qlearning import discretize
import trace_alibaba as T
T.JITTER_SEED = 2027; T._cache.clear()   # stage 5: new within-second jitter (no unused windows left)
from stable_baselines3 import DQN, PPO
SEED0, EPISODES, MD, OUT = 40_000, 30, "models_n3", "results_controls5"
os.makedirs(OUT, exist_ok=True)
def sb3(m): return lambda env: int(m.predict(env._obs(), deterministic=True)[0])
def load(tag, algo): return [(f"{tag}_sel_seed{s}.zip", sb3(algo.load(os.path.join(MD, f"{tag}_sel_seed{s}.zip"), device="cpu"))) for s in range(10)]
def odd_window(episode, rate, n=300):
    gaps, types = T._load(); w = int(round(episode * 66 / 30)) + 1; i0 = min(w * n, len(types) - n)
    g = gaps[i0:i0 + n - 1]; return g / g.mean() / rate, types[i0:i0 + n]
scen = dict(SCENARIOS)
scen["trace_alibaba"] = (list(E.LOADS), 300, lambda ld, e: E.EdgeFogEnv(300, load=ld, trace=odd_window(e, E.LOADS[ld])))
import edge_fog_env as _E2
def sb3c(m): return lambda env: int(m.predict(_E2.coarse_obs(env._obs()), deterministic=True)[0])
def loadc(tag): return [(f"{tag}_sel_seed{s}.zip", sb3c(DQN.load(os.path.join(MD, f"{tag}_sel_seed{s}.zip"), device="cpu"))) for s in range(10)]
P = {"DQN, weights 0.5/0.5/1": load("dqn_w55", DQN), "DQN, weights 0.9/0.1/1": load("dqn_w91", DQN),
     "DQN, weights 0.7/0.3/3": load("dqn_b3", DQN), "DQN, coarse state": loadc("dqn_coarse")}
def variants(name, ld):
    return P[name]
raw = os.path.join(OUT, "raw.csv"); fout = open(raw, "w", newline=""); wr = csv.writer(fout); METRICS = None; t0 = time.time()
for sc, (loads, n, build) in scen.items():
    for ld in loads:
        for name in P:
            per = []
            for mid, pol in variants(name, ld):
                rows = []
                for e in range(EPISODES):
                    for attempt in range(3):
                        env = build(ld, e); env.reset(seed=SEED0 + e); d, info, dts = False, {}, []
                        while not d:
                            ts = time.perf_counter_ns(); a = pol(env); dts.append(time.perf_counter_ns() - ts)
                            _, _, d, _, info = env.step(a)
                        restore()
                        if max(dts) < 1_000_000_000: break
                    if sc.startswith("dyn_"):
                        win = env.records[100:200]
                        info["window_sla_pct"] = float(np.mean([x[4] for x in win]) * 100)
                        info["window_latency_ms"] = float(np.mean([x[2] for x in win]) * 1000)
                    share = info.pop("action_share"); info.update({f"share_{k}": float(s) for k, s in zip(NODE_LIST, share)})
                    info["decision_us_mean"] = float(np.mean(dts) / 1000); info["decision_us_p99"] = float(np.percentile(dts, 99) / 1000)
                    if METRICS is None:
                        METRICS = sorted(k for k in info if k not in ("window_sla_pct", "window_latency_ms")) + ["window_sla_pct", "window_latency_ms"]
                        wr.writerow(["scenario", "load", "policy", "model", "episode"] + METRICS)
                    rows.append([sc, ld, name, mid, e] + [f"{info.get(k, float('nan')):.6f}" for k in METRICS]); per.append(info["sla_violation_pct"])
                wr.writerows(rows); fout.flush()
            print(f"  {sc:16s} {ld:12s} {name:36s} SLA {np.mean(per):6.2f}%  [{(time.time() - t0) / 60:.1f} min]", flush=True)
fout.close(); print(f"Done in {(time.time() - t0) / 60:.1f} min", flush=True)
