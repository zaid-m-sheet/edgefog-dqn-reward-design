"""
Edge-Fog-Cloud task scheduling environment (version 2).

Changes from version 1
----------------------
* Event-driven timing: tasks arrive by a Poisson process with rate LAMBDA
  (tasks/second). Every node and every network link is a FIFO server with a
  "busy-until" time, so queues drain with the simulated clock instead of
  only when a new task is sent to the same node.
* Workload levels (light / medium / heavy) are arrival rates, not task mixes.
* Energy is split in two:
    - EDGE energy (primary metric and reward term): the dynamic energy drawn
      by the Raspberry Pi devices = (P_active - P_idle) x compute time when a
      Pi executes the task + P_tx x transmit time when the master Pi sends
      the task over a link. This is the quantity an INA219 sensor on the Pi
      measures in the hardware stage.
    - SYSTEM energy (secondary metric): active power x compute time at the
      executing node (fog/cloud included) + transmission energy.
  Waiting time is not charged at full node power.
* Reward = -(w_L * latency/deadline + w_E * energy/E_REF) - SLA penalty.
  The task-type -> node bonus of version 1 is disabled by default
  (shaping=False) and kept only for the ablation experiment.

Version 3 additions (revision; all OFF by default, so the default
environment is identical to version 2 and the version-2 results reproduce):
* reward_weights=(w_L, w_E, beta)   reward-weight sensitivity runs
* reward_mode="aw"                  adaptive-weight reward of AW-DQN [24]
* obs_mode="coarse"                 the 20-d one-hot version of the tabular
                                    Q-learning state (observation-quality control)
* init_backlog={...}                non-empty start (persistent congestion)
* warmup=W                          first W tasks are run but excluded from metrics
* trace=(gaps, types)               trace-driven arrivals (Alibaba 2018)
* metrics() also returns p50/p99 latency, SLA violation per task class and the
  mean node/link backlog seen by arriving tasks.

All hardware and network numbers below are MODEL ASSUMPTIONS for simulation.
They must be reported as such in the paper and replaced by measured values
in the hardware stage.
"""
from typing import Dict, Optional, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# ---------------------------------------------------------------------------
# 1. Hardware and network model (assumptions)
# ---------------------------------------------------------------------------
NODE_LIST = ["Pi4_Master", "Pi4_Peer", "Laptop_Fog", "Cloud_Server"]

NODES = {
    #               effective MIPS   idle W   active W   RAM GB
    "Pi4_Master":   {"mips": 4500,  "p_idle": 2.7, "p_active": 6.4,  "ram_gb": 4},
    "Pi4_Peer":     {"mips": 4500,  "p_idle": 2.7, "p_active": 6.4,  "ram_gb": 4},
    "Laptop_Fog":   {"mips": 18000, "p_idle": 8.0, "p_active": 35.0, "ram_gb": 12},
    "Cloud_Server": {"mips": 80000, "p_idle": 0.0, "p_active": 120.0, "ram_gb": 64},
}

# Link from the master Pi (where tasks arrive and the scheduler runs) to each
# node: one-way propagation delay (s) and bandwidth (Mbit/s). Local execution
# uses no link.
LINKS = {
    "Pi4_Master":   None,
    "Pi4_Peer":     {"delay_s": 0.004, "mbps": 50.0},   # Wi-Fi
    "Laptop_Fog":   {"delay_s": 0.002, "mbps": 100.0},  # wired LAN
    "Cloud_Server": {"delay_s": 0.035, "mbps": 20.0},   # WAN uplink
}
P_TX_W = 1.3          # extra power of the master Pi radio while transmitting
# Transmit-power sensitivity (W per destination node index 0..3; index 0 = local,
# no transmission). Used only for reporting, never for decisions.
PTX_SENSITIVITY = {
    "ptx_lan_low": (0.0, 1.3, 0.5, 1.3),   # wired LAN interface cheaper than Wi-Fi
    "ptx_low":     (0.0, 0.5, 0.5, 0.5),
    "ptx_high":    (0.0, 2.0, 2.0, 2.0),
}

# ---------------------------------------------------------------------------
# 2. Task model
# ---------------------------------------------------------------------------
TASK_TYPES = ["gas_emergency", "audio_mic", "vision_medium",
              "vision_heavy_ai", "batch_cloud_analytics"]

TASK_SPECS = {
    #                         data KB          CPU (million instr.)  deadline s
    "gas_emergency":         {"kb": (0.5, 2.0),       "mi": (5, 15),       "sla": 0.010},
    "audio_mic":             {"kb": (20.0, 80.0),     "mi": (50, 120),     "sla": 0.100},
    "vision_medium":         {"kb": (150.0, 350.0),   "mi": (300, 600),    "sla": 0.500},
    "vision_heavy_ai":       {"kb": (500.0, 1500.0),  "mi": (1200, 2500),  "sla": 1.000},
    "batch_cloud_analytics": {"kb": (2000.0, 5000.0), "mi": (3000, 7000),  "sla": 3.000},
}
DEFAULT_MIX = [0.2, 0.2, 0.2, 0.2, 0.2]

# Arrival rates (tasks per second) for the three workload levels.
LOADS = {"Light": 8.0, "Medium": 14.0, "Heavy": 20.0}

# Task-type -> node rule (the "Static type-based rule" baseline and the
# optional shaping signal used only in the ablation).
TYPE_RULE = {"gas_emergency": 0, "audio_mic": 1, "vision_medium": 2,
             "vision_heavy_ai": 2, "batch_cloud_analytics": 3}

# Reward constants
W_LAT, W_ENE, SLA_PENALTY = 0.7, 0.3, 1.0
E_REF = 2.0           # J, edge-energy normaliser
MAX_BACKLOG = 5.0     # s, normaliser for queue backlogs in the state

# Adaptive-weight reward of AW-DQN (Sravan and Shaik [24]); base weights and
# multipliers from their config.yaml. Adaptation to this simulator: utilisation
# of a node = min(backlog / AW_QREF, 1); overload = sum max(0, backlog/AW_QREF - 1)^2;
# high-priority tasks = the two task types with deadlines <= 100 ms.
AW_BASE = (0.35, 0.25, 0.30, 0.10)           # latency, energy, SLA, overload
AW_PEAK_UTIL, AW_OFFPEAK_UTIL = 0.80, 0.40
AW_PEAK_BOOST, AW_OFFPEAK_BOOST, AW_PRIO_BOOST = 1.40, 1.30, 1.35
AW_QREF = 1.0                                # s of queued work = fully utilised
HIGH_PRIORITY = {"gas_emergency", "audio_mic"}


def coarse_obs(full: np.ndarray) -> np.ndarray:
    """20-d one-hot encoding of the tabular Q-learning state: task type (5),
    3 backlog levels of each of the 4 nodes (12) and of the cloud link (3)."""
    def lvl(x):
        return 0 if x < 0.02 else (1 if x < 0.10 else 2)
    v = np.zeros(20, dtype=np.float32)
    v[int(np.argmax(full[:5]))] = 1.0
    for i, x in enumerate(full[8:12]):
        v[5 + 3 * i + lvl(x)] = 1.0
    v[17 + lvl(full[14])] = 1.0
    return v


class Task:
    __slots__ = ("tid", "ttype", "kb", "mi", "sla", "arrival")

    def __init__(self, tid: int, ttype: str, rng: np.random.Generator, arrival: float):
        s = TASK_SPECS[ttype]
        self.tid, self.ttype, self.arrival = tid, ttype, arrival
        self.kb = float(rng.uniform(*s["kb"]))
        self.mi = float(rng.uniform(*s["mi"]))
        self.sla = s["sla"]


def estimate(task: Task, node: str, now: float, node_free: Dict[str, float],
             link_free: Dict[str, float]) -> Tuple[float, float, float, float, float]:
    """Return (latency, edge_energy, finish_time, new_link_free, system_energy) if the
    task were sent to `node` now. Used by the environment and the greedy
    baselines, so they share exactly the same physics."""
    spec = NODES[node]
    comp = task.mi / spec["mips"]
    link = LINKS[node]
    if link is None:
        ready, tx_time, new_link_free = now, 0.0, None
    else:
        tx_start = max(now, link_free[node])
        tx_time = task.kb * 8.0 / (link["mbps"] * 1000.0)
        new_link_free = tx_start + tx_time
        ready = new_link_free + link["delay_s"]
    start = max(ready, node_free[node])
    finish = start + comp
    latency = finish - now
    tx_energy = P_TX_W * tx_time
    edge_energy = tx_energy + ((spec["p_active"] - spec["p_idle"]) * comp if node.startswith("Pi4") else 0.0)
    system_energy = spec["p_active"] * comp + tx_energy
    return latency, edge_energy, finish, new_link_free, system_energy


class EdgeFogEnv(gym.Env):
    """One step = one arriving task; the action selects the execution node."""
    metadata = {"render_modes": []}

    def __init__(self, tasks_per_episode: int = 200, load: Optional[str] = "Medium",
                 arrival_rate: Optional[float] = None, mix=None,
                 randomize_load: bool = False, shaping: bool = False,
                 reward_weights=None, reward_mode: str = "fixed", obs_mode: str = "full",
                 init_backlog: Optional[dict] = None, warmup: int = 0, trace=None):
        super().__init__()
        self.w_lat, self.w_ene, self.sla_pen = reward_weights if reward_weights is not None \
            else (W_LAT, W_ENE, SLA_PENALTY)
        self.reward_mode, self.obs_mode = reward_mode, obs_mode
        self.init_backlog, self.warmup, self.trace = init_backlog, int(warmup), trace
        self.n_tasks = tasks_per_episode
        self.load = load
        self.fixed_rate = arrival_rate
        self.mix = np.array(mix if mix is not None else DEFAULT_MIX, dtype=float)
        self.mix /= self.mix.sum()
        self.randomize_load = randomize_load
        self.shaping = shaping
        self.action_space = spaces.Discrete(len(NODE_LIST))
        # 5 one-hot type + 3 task attributes + 4 node backlogs + 3 link backlogs
        # + 4 estimated latencies (relative to the deadline) + 4 estimated edge energies.
        # The last 8 features give the agent the same per-node estimates that the
        # greedy baselines use, so the comparison is on equal information.
        self.observation_space = spaces.Box(0.0, 1.0, shape=(20 if obs_mode == "coarse" else 23,),
                                            dtype=np.float32)
        self.rng = np.random.default_rng()

    # ------------------------------------------------------------------
    def _new_task(self) -> Task:
        if self.trace is not None:             # trace-driven arrivals and task classes
            gaps, types = self.trace
            k = self.tasks_generated
            if k > 0:
                self.now += float(gaps[k - 1])
            ttype = TASK_TYPES[int(types[k])]
            t = Task(self.tasks_generated, ttype, self.rng, self.now)
            self.tasks_generated += 1
            return t
        if self.tasks_generated > 0:
            self.now += self.rng.exponential(1.0 / self.rate)
        ttype = TASK_TYPES[int(self.rng.choice(5, p=self.mix))]
        t = Task(self.tasks_generated, ttype, self.rng, self.now)
        self.tasks_generated += 1
        return t

    def _obs(self) -> np.ndarray:
        t = self.task
        onehot = np.zeros(5, dtype=np.float32)
        onehot[TASK_TYPES.index(t.ttype)] = 1.0
        attrs = [min(t.kb / 5000.0, 1.0), min(t.mi / 7000.0, 1.0), min(t.sla / 3.0, 1.0)]
        nodes = [min(max(self.node_free[n] - self.now, 0.0) / MAX_BACKLOG, 1.0) for n in NODE_LIST]
        links = [min(max(self.link_free[n] - self.now, 0.0) / MAX_BACKLOG, 1.0) for n in NODE_LIST[1:]]
        est = [estimate(t, n, self.now, self.node_free, self.link_free) for n in NODE_LIST]
        est_lat = [min(e[0] / t.sla, 10.0) / 10.0 for e in est]
        est_ene = [min(e[1] / E_REF, 10.0) / 10.0 for e in est]
        full = np.concatenate([onehot, attrs, nodes, links, est_lat, est_ene]).astype(np.float32)
        return coarse_obs(full) if self.obs_mode == "coarse" else full

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.randomize_load:
            self.rate = float(self.rng.uniform(min(LOADS.values()) * 0.75, max(LOADS.values()) * 1.15))
        elif self.fixed_rate is not None:
            self.rate = float(self.fixed_rate)
        else:
            self.rate = LOADS[self.load]
        self.now = 0.0
        self.node_free = {n: 0.0 for n in NODE_LIST}
        self.link_free = {n: 0.0 for n in NODE_LIST}
        if self.init_backlog:                  # non-empty start (seconds of queued work)
            for n, v in self.init_backlog.get("node", {}).items():
                self.node_free[n] = float(v)
            for n, v in self.init_backlog.get("link", {}).items():
                self.link_free[n] = float(v)
        self.tasks_generated = 0
        self.records = []           # per-task results for metrics
        self.backlog_log = []       # node/link backlog seen by each arriving task
        self.task = self._new_task()
        return self._obs(), {}

    def step(self, action: int):
        node = NODE_LIST[int(action)]
        t = self.task
        self.backlog_log.append([max(self.node_free[n] - self.now, 0.0) for n in NODE_LIST]
                                + [max(self.link_free[n] - self.now, 0.0) for n in NODE_LIST[1:]])
        lat, ene, finish, new_link_free, sys_e = estimate(t, node, self.now, self.node_free, self.link_free)
        self.node_free[node] = finish
        if new_link_free is not None:
            self.link_free[node] = new_link_free
        violated = lat > t.sla
        link = LINKS[node]
        tx_time = 0.0 if link is None else t.kb * 8.0 / (link["mbps"] * 1000.0)
        self.records.append((t.ttype, int(action), lat, ene, violated, t.arrival, finish, sys_e, tx_time))

        if self.reward_mode == "aw":
            reward = self._aw_reward(t, lat, ene)
        else:
            reward = -(self.w_lat * min(lat / t.sla, 10.0) + self.w_ene * min(ene / E_REF, 10.0))
            if violated:
                reward -= self.sla_pen
        if self.shaping:                       # ablation only
            reward += 1.0 if int(action) == TYPE_RULE[t.ttype] else -0.5

        terminated = len(self.records) >= self.n_tasks + self.warmup
        if not terminated:
            self.task = self._new_task()
        info = self.metrics() if terminated else {}
        return self._obs(), float(reward), terminated, False, info

    def _aw_reward(self, t: Task, lat: float, ene: float) -> float:
        """Adaptive-weight reward of AW-DQN [24], evaluated after the placement."""
        back = [max(self.node_free[n] - self.now, 0.0) for n in NODE_LIST]
        util = float(np.mean([min(b / AW_QREF, 1.0) for b in back]))
        overload = min(sum(max(0.0, b / AW_QREF - 1.0) ** 2 for b in back), 10.0)
        sla_cost = 1.0 + min((lat - t.sla) / t.sla, 9.0) if lat > t.sla else 0.0
        lam = list(AW_BASE)
        if util > AW_PEAK_UTIL:
            lam[2] *= AW_PEAK_BOOST; lam[3] *= AW_PEAK_BOOST
        if util < AW_OFFPEAK_UTIL:
            lam[1] *= AW_OFFPEAK_BOOST
        if t.ttype in HIGH_PRIORITY:
            lam[0] *= AW_PRIO_BOOST; lam[2] *= AW_PRIO_BOOST
        s = sum(lam)
        lam = [x / s for x in lam]
        return -(lam[0] * min(lat / t.sla, 10.0) + lam[1] * min(ene / E_REF, 10.0)
                 + lam[2] * sla_cost + lam[3] * overload)

    # ------------------------------------------------------------------
    def metrics(self) -> Dict[str, float]:
        r = self.records[self.warmup:]
        lat = np.array([x[2] for x in r]); ene = np.array([x[3] for x in r])
        viol = np.array([x[4] for x in r]); arr = np.array([x[5] for x in r])
        fin = np.array([x[6] for x in r])
        makespan = max(fin.max() - arr.min(), 1e-9)
        return {
            "latency_ms": float(lat.mean() * 1000), "p95_ms": float(np.percentile(lat, 95) * 1000),
            "edge_energy_j_per_task": float(ene.mean()), "edge_energy_j_total": float(ene.sum()),
            "system_energy_j_per_task": float(np.mean([x[7] for x in r])),
            "sla_violation_pct": float(viol.mean() * 100),
            "throughput_tps": float(len(r) / makespan),
            "goodput_tps": float((~viol).sum() / makespan),
            "action_share": np.bincount([x[1] for x in r], minlength=4) / len(r),
            **self._extra_metrics(r, lat, viol),
        }

    def _extra_metrics(self, r, lat, viol) -> Dict[str, float]:
        out = {"p50_ms": float(np.percentile(lat, 50) * 1000), "p99_ms": float(np.percentile(lat, 99) * 1000)}
        types = [x[0] for x in r]
        for tt in TASK_TYPES:
            m = np.array([ty == tt for ty in types])
            out[f"sla_{tt}_pct"] = float(viol[m].mean() * 100) if m.any() else float("nan")
        # post-hoc sensitivity of edge energy to the transmit power (decisions unchanged)
        for tag, ptx in PTX_SENSITIVITY.items():
            e_alt = [x[3] - P_TX_W * x[8] + ptx[x[1]] * x[8] for x in r]
            out[f"edge_energy_{tag}_j_per_task"] = float(np.mean(e_alt))
        bl = np.array(self.backlog_log[self.warmup:])
        names = [f"backlog_{n}_s" for n in NODE_LIST] + [f"linkbacklog_{n}_s" for n in NODE_LIST[1:]]
        for i, nm in enumerate(names):
            out[nm] = float(bl[:, i].mean())
        return out
