"""Measurement-calibrated version of the simulator (added 28 December 2026).

Importing this module BEFORE baselines.py or train_night3.py replaces the assumed parameters of edge_fog_env.py by
measured values. Queueing rules, state, rewards, and training code are unchanged.

Measured (medians or means; see calibrated_parameters.json for dates and runs):
  * compute time of one real task per class on two Raspberry Pi 4, a laptop, and a cloud virtual machine
  * energy per task above idle on both Raspberry Pi boards (INA219)
  * TCP throughput and round-trip time of the three links; one-way delay = half of the round-trip time
Still assumed: transmit power 1.3 W; active power of fog and cloud (system energy only, not used in the paper's calibrated table).
The data size of a class is the size of its input file, so tasks of one class are identical. The CPU-demand feature of
the state is the compute time on the master times 4,500 MIPS (the edge speed of the main simulator).
"""
import json
import os

import edge_fog_env as E

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "calibrated_parameters.json")) as _f:
    PAR = json.load(_f)

NODE = dict(zip(("master", "pi2", "fog", "cloud"), E.NODE_LIST))
COMP = {NODE[n]: {t: v / 1000 for t, v in zip(E.TASK_TYPES, ms)} for n, ms in PAR["compute_ms"].items()}
EDYN = {NODE[n]: {t: v / 1000 for t, v in zip(E.TASK_TYPES, mj)} for n, mj in PAR["energy_above_idle_mJ"].items()}
KB = dict(zip(E.TASK_TYPES, PAR["data_KB"]))

for _t in E.TASK_TYPES:
    _mi = COMP["Pi4_Master"][_t] * E.NODES["Pi4_Master"]["mips"]
    E.TASK_SPECS[_t]["kb"] = (KB[_t], KB[_t])
    E.TASK_SPECS[_t]["mi"] = (_mi, _mi)
for _n, _v in PAR["links"].items():
    E.LINKS[NODE[_n]] = {"mbps": _v["mbps"], "delay_s": _v["rtt_ms"] / 2000}
if PAR.get("loads_tasks_per_s"):
    E.LOADS.clear()
    E.LOADS.update(PAR["loads_tasks_per_s"])


def estimate(task, node, now, node_free, link_free):
    """Same rules as edge_fog_env.estimate, with measured compute time and energy per class and node."""
    comp, link = COMP[node][task.ttype], E.LINKS[node]
    if link is None:
        ready, tx_time, new_link_free = now, 0.0, None
    else:
        tx_time = task.kb * 8.0 / (link["mbps"] * 1000.0)
        new_link_free = max(now, link_free[node]) + tx_time
        ready = new_link_free + link["delay_s"]
    finish = max(ready, node_free[node]) + comp
    tx_energy = E.P_TX_W * tx_time
    return (finish - now, tx_energy + EDYN.get(node, {}).get(task.ttype, 0.0), finish, new_link_free,
            E.NODES[node]["p_active"] * comp + tx_energy)


E.estimate = estimate


def backlog_aware(env, state, lam=None):
    """Backlog-aware greedy of baselines.py with the measured compute time of each class."""
    lam = PAR["backlog_kappa"] if lam is None else lam
    t, best, best_c = env.task, 0, None
    for i, n in enumerate(E.NODE_LIST):
        lat, ene, _, new_lf, _ = estimate(t, n, env.now, env.node_free, env.link_free)
        added = COMP[n][t.ttype] + (0.0 if new_lf is None else new_lf - max(env.now, env.link_free[n]))
        c = (E.W_LAT * min(lat / t.sla, 10.0) + E.W_ENE * min(ene / E.E_REF, 10.0)
             + (E.SLA_PENALTY if lat > t.sla else 0.0) + lam * added)
        if best_c is None or c < best_c:
            best, best_c = i, c
    return best
