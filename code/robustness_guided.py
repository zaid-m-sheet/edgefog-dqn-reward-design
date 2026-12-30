"""Robustness runs of PROTOCOL_guided_robustness_2026-12-29.md.  python robustness_guided.py <main models> guided/models <part 0|1> <out>"""
import csv, glob, os, sys, time
sys.dont_write_bytecode = True
import numpy as np, torch
from stable_baselines3 import DQN, PPO
from guided_core import GuidedPolicy, make_env_class
torch.set_num_threads(1)
old, new, part, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
Env27, E = make_env_class("main")
import baselines as B, trace_alibaba as T
from scenarios import SCENARIOS, restore
T.JITTER_SEED = 2028; T._cache.clear()

def odd_window(e, rate, n=300):
    gaps, types = T._load(); w = int(round(e * 66 / 30)) + 1; i0 = min(w * n, len(types) - n); g = gaps[i0:i0 + n - 1]
    return g / g.mean() / rate, types[i0:i0 + n]

def added(t, n):
    l = E.LINKS[n]
    return t.mi / E.NODES[n]["mips"] + (0.0 if l is None else t.kb * 8 / (l["mbps"] * 1000))

def obs27(env):
    o = env._obs()
    return np.concatenate([o, [min(added(env.task, n) / 5, 1) for n in E.NODE_LIST]]).astype(np.float32)

rule = lambda env: int(B.backlog_aware(env, {}))
def guided(f):
    m = DQN(GuidedPolicy, Env27(300), buffer_size=10, policy_kwargs=dict(net_arch=[64, 64], kappa=8.0)); m.policy.load_state_dict(torch.load(f))
    return lambda env: int(m.predict(obs27(env), deterministic=True)[0])
def sb(f, A):
    m = A.load(f, device="cpu"); return lambda env: int(m.predict(env._obs(), deterministic=True)[0])
P = {"Guided DQN": [guided(f) for f in sorted(glob.glob(f"{new}/main_guided_seed*.pt"))], "Backlog-aware": [rule]}
for n, t, A in [("AW-DQN", "awdqn", DQN), ("DQN-Bal", "dqn_w55", DQN), ("DQN-Def", "dqn", DQN), ("PPO", "ppo_tuned", PPO)]:
    P[n] = [sb(f, A) for f in sorted(glob.glob(f"{old}/{t}_sel_seed*.zip"))]
    assert len(P[n]) == 10
P["Deadline-feasible"] = [lambda env: int(B.deadline_feasible(env, {}))]; P["Greedy cost"] = [lambda env: int(B.greedy_cost(env, {}))]
S = [("main", l) for l in E.LOADS] + [("dyn_wan", "Medium"), ("dyn_fog", "Medium"), ("dyn_bursty", "Medium"), ("mix_sensor", "Medium"), ("mix_vision", "Medium"),
     ("warm_start", "Heavy"), ("congested_start", "Heavy"), ("horizon_1000", "Medium")] + [("trace_alibaba", l) for l in E.LOADS]
w = csv.writer(open(f"{out}/robustness_raw_{part}.csv", "w", newline="")); w.writerow("scenario load policy model episode sla_violation_pct latency_ms edge_energy_j_per_task gas_miss_pct differs_from_rule_pct".split())
only = os.environ.get("ONLY")  # e.g. ONLY=trace_alibaba runs that scenario alone
S = [x for x in S if not only or x[0] == only]
for sc, ld in S[part::2]:
    build = SCENARIOS[sc][2] if sc != "trace_alibaba" else (lambda ld, e: E.EdgeFogEnv(300, load=ld, trace=odd_window(e, E.LOADS[ld])))
    for name, ms in P.items():
        for k, pol in enumerate(ms):
            for e in range(30):
                env = build(ld, e); env.reset(seed=95_000 + e); done, diff, n = False, 0, 0
                while not done:
                    a = pol(env)
                    if name == "Guided DQN": diff += a != rule(env)
                    n += 1; _, _, done, _, i = env.step(a)
                restore(); w.writerow([sc, ld, name, k, e, i["sla_violation_pct"], i["latency_ms"], i["edge_energy_j_per_task"], i["sla_gas_emergency_pct"], 100 * diff / n])
