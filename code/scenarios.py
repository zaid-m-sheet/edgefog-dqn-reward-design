"""
Test scenarios. Within one evaluation run every policy is reset with the same episode seeds
(30000-30029 for development, 40000-40029 for locked test 2), so all see the same task sequences.

Dynamic scenarios (same as evaluate_dynamic.py, Table 5 of the paper). Timing rules,
stated here because Reviewer 1 asked for them:
* A disturbance is switched by TASK INDEX: the parameters in force are those of the
  window when the task with index 100..199 is dispatched (the clock time of that
  dispatch), and the normal values otherwise.
* The new parameters apply only to tasks DISPATCHED while they are in force. A
  transmission or execution that has already been scheduled keeps the times computed
  at its dispatch; queued work is not re-timed when the parameters change.
* Each node and link serves tasks in the order in which the scheduler dispatched them
  (FIFO in dispatch order, Eq. (2): s = max(r, F_n)). If the propagation delay falls at
  recovery, a later task may reach the node before an earlier one, but it still starts
  after the earlier one finishes. event_trace() writes a per-task trace across both
  boundaries so this can be checked.
* DQN and all greedy policies observe the parameters in force at dispatch (the state
  estimates use the current link and node values); none of them sees future changes.
"""
import csv

import numpy as np

import edge_fog_env as E
from edge_fog_env import EdgeFogEnv, TASK_TYPES, LOADS, NODE_LIST, LINKS, NODES
from trace_alibaba import trace_window

WIN = (100, 200)
ORIG_LINK = dict(E.LINKS["Cloud_Server"])
ORIG_FOG = E.NODES["Laptop_Fog"]["mips"]


def restore():
    E.LINKS["Cloud_Server"].update(ORIG_LINK)
    E.NODES["Laptop_Fog"]["mips"] = ORIG_FOG


class DynamicEnv(EdgeFogEnv):
    def __init__(self, scenario, **kw):
        super().__init__(**kw)
        self.scenario = scenario

    def _set(self, tid):
        restore()
        inside = WIN[0] <= tid < WIN[1]
        if self.scenario == "WAN degradation" and inside:
            E.LINKS["Cloud_Server"].update({"mbps": 4.0, "delay_s": 0.120})
        if self.scenario == "Fog CPU contention" and inside:
            E.NODES["Laptop_Fog"]["mips"] = ORIG_FOG * 0.3

    def _obs(self):
        self._set(self.task.tid)
        return super()._obs()

    def step(self, action):
        self._set(self.task.tid)
        return super().step(action)

    def reset(self, seed=None, options=None):
        self.phase, self.phase_end = 0, None
        return super().reset(seed=seed, options=options)

    def _new_task(self):
        if self.scenario != "Bursty arrivals":
            return super()._new_task()
        rates, means = (7.0, 28.0), (4.0, 2.0)
        if self.phase_end is None:
            self.phase_end = self.rng.exponential(means[self.phase])
        if self.tasks_generated > 0:
            t = self.now
            while True:
                dt = self.rng.exponential(1.0 / rates[self.phase])
                if t + dt <= self.phase_end:
                    t += dt; break
                t = self.phase_end
                self.phase = 1 - self.phase
                self.phase_end = t + self.rng.exponential(means[self.phase])
            self.now = t
        ttype = TASK_TYPES[int(self.rng.choice(5, p=self.mix))]
        task = E.Task(self.tasks_generated, ttype, self.rng, self.now)
        self.tasks_generated += 1
        return task


MIX_SENSOR = [0.35, 0.35, 0.10, 0.10, 0.10]     # mostly small, urgent tasks
MIX_VISION = [0.10, 0.10, 0.35, 0.35, 0.10]     # mostly vision tasks
CONGESTED = {"node": {"Pi4_Master": 1.0, "Pi4_Peer": 1.0, "Laptop_Fog": 2.0, "Cloud_Server": 3.0},
             "link": {"Laptop_Fog": 0.5, "Cloud_Server": 3.0}}

# name -> (loads, episode length, builder(load, episode) -> env)
SCENARIOS = {
    "main":            (list(LOADS), 300, lambda ld, e: EdgeFogEnv(300, load=ld)),
    "dyn_baseline":    (["Medium"], 300, lambda ld, e: DynamicEnv("Baseline", tasks_per_episode=300, load=ld)),
    "dyn_wan":         (["Medium"], 300, lambda ld, e: DynamicEnv("WAN degradation", tasks_per_episode=300, load=ld)),
    "dyn_fog":         (["Medium"], 300, lambda ld, e: DynamicEnv("Fog CPU contention", tasks_per_episode=300, load=ld)),
    "dyn_bursty":      (["Medium"], 300, lambda ld, e: DynamicEnv("Bursty arrivals", tasks_per_episode=300, load=ld)),
    "mix_sensor":      (["Medium"], 300, lambda ld, e: EdgeFogEnv(300, load=ld, mix=MIX_SENSOR)),
    "mix_vision":      (["Medium"], 300, lambda ld, e: EdgeFogEnv(300, load=ld, mix=MIX_VISION)),
    "independent_load": (["Random 6-23"], 300, lambda ld, e: EdgeFogEnv(300, randomize_load=True)),
    "warm_start":      (["Medium", "Heavy"], 300, lambda ld, e: EdgeFogEnv(300, load=ld, warmup=300)),
    "congested_start": (["Medium", "Heavy"], 300, lambda ld, e: EdgeFogEnv(300, load=ld, init_backlog=CONGESTED)),
    "horizon_100":     (list(LOADS), 100, lambda ld, e: EdgeFogEnv(100, load=ld)),
    "horizon_1000":    (["Medium"], 1000, lambda ld, e: EdgeFogEnv(1000, load=ld)),
    "trace_alibaba":   (list(LOADS), 300, lambda ld, e: EdgeFogEnv(300, load=ld, trace=trace_window(e, LOADS[ld]))),
}


def event_trace(policy, path, scenario="WAN degradation", seed=10_000, rows=((90, 110), (190, 210))):
    """Per-task timing across the disturbance boundaries for one episode."""
    env = DynamicEnv(scenario, tasks_per_episode=300, load="Medium")
    env.reset(seed=seed)
    out, done, st = [], False, {"seed": seed}
    while not done:
        tid = env.task.tid
        env._set(tid)
        a = policy(env, st)
        node = NODE_LIST[a]
        t = env.task
        link = LINKS[node]
        if link is None:
            tx_start = tx_end = ready = env.now; mbps = delay = float("nan")
        else:
            mbps, delay = link["mbps"], link["delay_s"]
            tx_start = max(env.now, env.link_free[node])
            tx_end = tx_start + t.kb * 8.0 / (mbps * 1000.0)
            ready = tx_end + delay
        start = max(ready, env.node_free[node])
        mips = NODES[node]["mips"]
        if any(a0 <= tid < b0 for a0, b0 in rows):
            out.append([tid, t.ttype, f"{t.arrival:.4f}", node, mbps, delay, mips, f"{tx_start:.4f}", f"{tx_end:.4f}",
                        f"{ready:.4f}", f"{start:.4f}", f"{start + t.mi / mips:.4f}",
                        f"{(start + t.mi / mips - t.arrival) * 1000:.1f}", int(t.sla * 1000)])
        _, _, done, _, _ = env.step(a)
    restore()
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "type", "arrival_s", "node", "link_mbps", "link_delay_s", "node_mips", "tx_start_s",
                    "tx_end_s", "node_arrival_s", "start_s", "finish_s", "latency_ms", "deadline_ms"])
        w.writerows(out)
