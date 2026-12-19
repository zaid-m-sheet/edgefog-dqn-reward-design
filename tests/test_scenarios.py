"""Tests of the dynamic scenarios: when a disturbance applies, that queued work keeps its
times, and that FIFO service holds across the WAN recovery boundary."""
import csv
import os

import numpy as np
import pytest

import edge_fog_env as E
import scenarios as S
from conftest import RESULTS


def run(env, policy, seed=40_000):
    env.reset(seed=seed)
    done = False
    while not done:
        _, _, done, _, _ = env.step(policy(env))
    S.restore()
    return env


def test_wan_parameters_apply_only_to_tasks_100_to_199():
    env = S.DynamicEnv("WAN degradation", tasks_per_episode=300, load="Medium")
    env.reset(seed=40_000)
    seen = {}
    done = False
    while not done:
        tid = env.task.tid
        env._set(tid)
        seen[tid] = (E.LINKS["Cloud_Server"]["mbps"], E.LINKS["Cloud_Server"]["delay_s"])
        _, _, done, _, _ = env.step(0)
    S.restore()
    assert all(seen[t] == (4.0, 0.120) for t in range(100, 200))
    assert all(seen[t] == (20.0, 0.035) for t in list(range(100)) + list(range(200, 300)))
    assert E.LINKS["Cloud_Server"] == {"delay_s": 0.035, "mbps": 20.0}    # restored


def test_fog_contention_slows_fog_to_30_percent_in_window():
    env = S.DynamicEnv("Fog CPU contention", tasks_per_episode=300, load="Medium")
    env.reset(seed=40_000)
    while env.task.tid < 150:
        env.step(0)
    env._set(env.task.tid)
    assert E.NODES["Laptop_Fog"]["mips"] == pytest.approx(18000 * 0.3)
    S.restore()
    assert E.NODES["Laptop_Fog"]["mips"] == 18000


def test_queued_work_is_not_retimed_at_window_start():
    """Finish times recorded at dispatch are final: the slower WAN does not move them."""
    env = S.DynamicEnv("WAN degradation", tasks_per_episode=300, load="Medium")
    env.reset(seed=40_000)
    while env.task.tid < 99:
        env.step(3)
    env.step(3)                                          # task 99, normal WAN
    fin99 = env.records[-1][6]
    for _ in range(5):                                   # tasks 100-104, degraded WAN
        env.step(3)
    S.restore()
    assert env.records[99][6] == fin99


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_stored_boundary_trace_is_fifo_per_node():
    rows = _rows(os.path.join(RESULTS, "event_trace", "wan_forced_cloud_boundary_seed40000.csv"))
    last_finish = {}
    for r in sorted(rows, key=lambda r: int(r["task"])):
        n = r["node"]
        if n in last_finish:
            assert float(r["start_s"]) >= last_finish[n] - 1e-4
        assert float(r["start_s"]) >= float(r["node_arrival_s"]) - 1e-4
        last_finish[n] = float(r["finish_s"])


def test_stored_boundary_trace_shows_overtaking_but_fifo_start():
    """At recovery task 200 reaches the cloud before task 199 yet starts after it."""
    rows = {int(r["task"]): r for r in _rows(os.path.join(RESULTS, "event_trace",
                                                          "wan_forced_cloud_boundary_seed40000.csv"))}
    assert float(rows[200]["node_arrival_s"]) < float(rows[199]["node_arrival_s"])
    assert float(rows[200]["start_s"]) >= float(rows[199]["finish_s"]) - 1e-4


def test_event_trace_of_greedy_cost_reproduces(tmp_path):
    from baselines import HEURISTICS, NEW_HEURISTICS
    H = dict(HEURISTICS); H.update(NEW_HEURISTICS)
    for tag, scen in [("wan", "WAN degradation"), ("fog", "Fog CPU contention")]:
        out = tmp_path / f"{tag}.csv"
        S.event_trace(lambda env, st: int(H["Greedy cost"](env, {})), str(out), scen, 40_000)
        with open(out) as a, open(os.path.join(RESULTS, "event_trace", f"{tag}_greedycost_seed40000.csv")) as b:
            assert a.read() == b.read()


def test_bursty_arrivals_are_seeded():
    a = run(S.DynamicEnv("Bursty arrivals", tasks_per_episode=300, load="Medium"), lambda env: 0)
    b = run(S.DynamicEnv("Bursty arrivals", tasks_per_episode=300, load="Medium"), lambda env: 0)
    assert [x[5] for x in a.records] == [x[5] for x in b.records]
    gaps = np.diff([x[5] for x in a.records])
    assert gaps.min() >= 0


def test_every_scenario_builds_and_runs_one_episode():
    import trace_alibaba as T
    if not os.path.exists(T.PATH):
        pytest.skip("Alibaba trace file not present; see code/data/README.md")
    T.JITTER_SEED = 2027; T._cache.clear()
    try:
        for name, (loads, n, build) in S.SCENARIOS.items():
            env = build(loads[0], 0)
            env.reset(seed=40_000)
            steps, done, info = 0, False, {}
            while not done:
                _, _, done, _, info = env.step(0)
                steps += 1
            S.restore()
            assert steps == n + env.warmup, name
            assert 0.0 <= info["sla_violation_pct"] <= 100.0
    finally:
        T.JITTER_SEED = 2026; T._cache.clear()
