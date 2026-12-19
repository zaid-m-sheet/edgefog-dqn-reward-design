"""Classical and heuristic scheduling policies used as baselines.
Every policy has the signature policy(env, state) -> action, where `state` is a
small dict a policy may use to keep memory (e.g., Round Robin's pointer)."""
import numpy as np
from edge_fog_env import NODE_LIST, TYPE_RULE, estimate, W_LAT, W_ENE, E_REF, SLA_PENALTY


def fcfs_edge_only(env, state):
    """FCFS on the master edge node: every task runs locally in arrival order."""
    return 0


def round_robin(env, state):
    a = state.get("rr", 0)
    state["rr"] = (a + 1) % len(NODE_LIST)
    return a


def random_policy(env, state):
    # own generator, so the task sequence stays identical across policies
    if "rng" not in state:
        state["rng"] = np.random.default_rng(state.get("seed", 0) + 99_991)
    return int(state["rng"].integers(len(NODE_LIST)))


def static_cloud(env, state):
    return 3


def static_type_rule(env, state):
    """Fixed task-type -> node mapping (named 'Optimal Policy' in version 1)."""
    return TYPE_RULE[env.task.ttype]


def greedy_eft(env, state):
    """Earliest finish time: pick the node with the smallest estimated latency."""
    lats = [estimate(env.task, n, env.now, env.node_free, env.link_free)[0] for n in NODE_LIST]
    return int(np.argmin(lats))


def greedy_cost(env, state):
    """Myopic optimum of the one-step reward (same weights as the DQN reward)."""
    t = env.task
    best, best_c = 0, None
    for i, n in enumerate(NODE_LIST):
        lat, ene, *_ = estimate(t, n, env.now, env.node_free, env.link_free)
        c = W_LAT * min(lat / t.sla, 10.0) + W_ENE * min(ene / E_REF, 10.0) + (SLA_PENALTY if lat > t.sla else 0.0)
        if best_c is None or c < best_c:
            best, best_c = i, c
    return best


HEURISTICS = {
    "FCFS (edge only)": fcfs_edge_only,
    "Round Robin": round_robin,
    "Random": random_policy,
    "Static Cloud": static_cloud,
    "Static type rule": static_type_rule,
    "Greedy EFT": greedy_eft,
    "Greedy cost": greedy_cost,
}


def run_episode(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    state = {"seed": seed}
    done = False
    info = {}
    while not done:
        a = policy(env, state) if callable(policy) else policy
        obs, r, done, _, info = env.step(a)
    return info


# ---------------------------------------------------------------------------
# Version 3: non-learning policies that look at deadlines and backlogs
# (Reviewer 2, comment 2). Both use only the per-node estimates of the state.
# ---------------------------------------------------------------------------
import json as _json
import os as _os


def deadline_feasible(env, state):
    """Among nodes whose estimated latency meets the deadline, choose the one with
    the lowest edge energy (ties: lower latency); if none meets it, the earliest finish."""
    t = env.task
    est = [estimate(t, n, env.now, env.node_free, env.link_free) for n in NODE_LIST]
    ok = [i for i, e in enumerate(est) if e[0] <= t.sla]
    if ok:
        return min(ok, key=lambda i: (round(est[i][1], 12), est[i][0]))
    return int(np.argmin([e[0] for e in est]))


BACKLOG_LAMBDA = 1.0
if _os.path.exists("models/backlog_lambda.json"):
    with open("models/backlog_lambda.json") as _f:
        BACKLOG_LAMBDA = float(_json.load(_f)["lambda"])


def backlog_aware(env, state, lam=None):
    """Greedy cost plus a penalty on the service time the task adds to the queue of the
    chosen node and link (the work that later tasks will have to wait behind).
    The weight lambda is tuned on the validation episodes (tune_heuristics.py)."""
    lam = BACKLOG_LAMBDA if lam is None else lam
    t = env.task
    best, best_c = 0, None
    for i, n in enumerate(NODE_LIST):
        lat, ene, finish, new_lf, _ = estimate(t, n, env.now, env.node_free, env.link_free)
        added = t.mi / __import__("edge_fog_env").NODES[n]["mips"] + (0.0 if new_lf is None else
                 new_lf - max(env.now, env.link_free[n]))
        c = W_LAT * min(lat / t.sla, 10.0) + W_ENE * min(ene / E_REF, 10.0) + (SLA_PENALTY if lat > t.sla else 0.0) \
            + lam * added
        if best_c is None or c < best_c:
            best, best_c = i, c
    return best


NEW_HEURISTICS = {
    "Deadline-feasible min-energy": deadline_feasible,
    "Backlog-aware greedy": backlog_aware,
}
