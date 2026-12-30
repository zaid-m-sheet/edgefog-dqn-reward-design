"""Test runs of PROTOCOL_guided_kappa_2026-12-29.md.  python evaluate_kappa.py main|cal <old models> """
import csv, glob, sys
sys.dont_write_bytecode = True
import numpy as np, torch
from stable_baselines3 import DQN
from guided_core import GuidedPolicy, make_env_class
torch.set_num_threads(1)
sim, old = sys.argv[1:3]
Env, E = make_env_class(sim)
if sim == "cal":
    from calib_env import backlog_aware
else:
    from baselines import backlog_aware
P = {}
for k in (0, 2, 4, 8, 16):
    fs = sorted(glob.glob({0: f"guided/models/{sim}_costprior_seed*.pt", 8: f"guided/models/{sim}_guided_seed*.pt"}.get(k, f"guided/kappa_models/{sim}_kappa{k}_seed*.pt")))
    assert len(fs) == 10, (k, len(fs))
    ms = []
    for f in fs:
        m = DQN(GuidedPolicy, Env(300), buffer_size=10, policy_kwargs=dict(net_arch=[64, 64], kappa=float(k))); m.policy.load_state_dict(torch.load(f)); ms.append(m)
    P["guided", k] = (Env, ms)
    P["rule", k] = (E.EdgeFogEnv, [None])
P["AW-DQN", ""] = (E.EdgeFogEnv, [DQN.load(f, device="cpu") for f in sorted(glob.glob(f"{old}/awdqn_sel_seed*.zip"))])
with open(f"guided/results/kappa_raw_{sim}.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow("sim load method kappa model episode sla_violation_pct latency_ms edge_energy_j_per_task gas_miss_pct".split())
    for load in E.LOADS:
        for (name, k), (K, ms) in P.items():
            for j, m in enumerate(ms):
                for e in range(30):
                    env = K(300, load=load); o, _ = env.reset(seed=97000 + e); done = False
                    while not done:
                        a = backlog_aware(env, {}, float(k)) if m is None else int(m.predict(o, deterministic=True)[0])
                        o, _, done, _, i = env.step(int(a))
                    w.writerow([sim, load, name, k, j, e, i["sla_violation_pct"], i["latency_ms"], i["edge_energy_j_per_task"], i["sla_gas_emergency_pct"]])
