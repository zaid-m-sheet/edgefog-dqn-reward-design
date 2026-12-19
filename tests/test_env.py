"""Unit tests of the environment: observation, physics of one dispatch, FIFO queues,
reward, episode length and metric definitions."""
import numpy as np
import pytest

import edge_fog_env as E
from edge_fog_env import EdgeFogEnv, NODE_LIST, NODES, LINKS, TASK_TYPES, estimate


def fresh(**kw):
    env = EdgeFogEnv(kw.pop("n", 50), load=kw.pop("load", "Medium"), **kw)
    env.reset(seed=123)
    return env


# ---------------------------------------------------------------- observation
def test_observation_has_23_features_in_unit_box():
    env = fresh()
    for _ in range(40):
        obs = env._obs()
        assert obs.shape == (23,) and obs.dtype == np.float32
        assert obs.min() >= 0.0 and obs.max() <= 1.0
        assert obs[:5].sum() == 1.0                      # one-hot task class
        env.step(env.action_space.sample())


def test_coarse_observation_is_one_hot_per_group():
    env = fresh(obs_mode="coarse")
    obs = env._obs()
    assert obs.shape == (20,)
    # class (5) + 3 levels for each of 4 nodes + 3 levels for the cloud link
    assert obs[:5].sum() == 1 and obs[17:20].sum() == 1
    for i in range(4):
        assert obs[5 + 3 * i: 8 + 3 * i].sum() == 1


def test_backlog_and_estimate_features_are_clipped():
    env = EdgeFogEnv(10, load="Medium", init_backlog={"node": {n: 100.0 for n in NODE_LIST}})
    obs, _ = env.reset(seed=1)
    assert np.all(obs[8:12] == 1.0)                     # backlog / 5 s, capped at 1
    assert np.all(obs[15:19] == 1.0)                    # latency / deadline capped at 10, then / 10


def test_same_seed_gives_same_tasks():
    seqs = []
    for _ in range(2):
        env = fresh()
        s = []
        for _ in range(30):
            t = env.task
            s.append((t.ttype, round(t.kb, 9), round(t.mi, 9), round(t.arrival, 9)))
            env.step(0)
        seqs.append(s)
    assert seqs[0] == seqs[1]


# ---------------------------------------------------------------- physics
def _task(ttype="vision_medium", kb=200.0, mi=400.0, arrival=0.0):
    t = E.Task(0, ttype, np.random.default_rng(0), arrival)
    t.kb, t.mi = kb, mi
    return t


def test_local_execution_uses_no_link():
    t = _task()
    free = {n: 0.0 for n in NODE_LIST}
    lat, ene, fin, link_free, sys_e = estimate(t, "Pi4_Master", 0.0, free, dict(free))
    comp = t.mi / NODES["Pi4_Master"]["mips"]
    assert link_free is None
    assert lat == pytest.approx(comp) and fin == pytest.approx(comp)
    assert ene == pytest.approx((6.4 - 2.7) * comp)
    assert sys_e == pytest.approx(6.4 * comp)


def test_cloud_dispatch_transmits_then_propagates():
    t = _task(kb=1000.0, mi=4000.0)
    free = {n: 0.0 for n in NODE_LIST}
    lat, ene, fin, link_free, sys_e = estimate(t, "Cloud_Server", 0.0, free, dict(free))
    tx = 1000.0 * 8 / (20.0 * 1000)                     # 0.4 s at 20 Mbit/s
    comp = 4000.0 / 80000
    assert link_free == pytest.approx(tx)
    assert fin == pytest.approx(tx + 0.035 + comp)
    assert ene == pytest.approx(E.P_TX_W * tx)          # the cloud's own power is not edge energy
    assert sys_e == pytest.approx(120.0 * comp + E.P_TX_W * tx)


def test_fifo_in_dispatch_order_eq2():
    """s = max(r, F_n): a second task on a busy node starts when the first one finishes."""
    env = fresh()
    first = env.task
    lat1, _, fin1, _, _ = estimate(first, "Pi4_Master", env.now, env.node_free, env.link_free)
    env.step(0)
    assert env.node_free["Pi4_Master"] == pytest.approx(fin1)     # finish fixed at dispatch
    second = env.task
    comp2 = second.mi / NODES["Pi4_Master"]["mips"]
    _, _, fin2, _, _ = estimate(second, "Pi4_Master", env.now, env.node_free, env.link_free)
    assert fin2 == pytest.approx(max(env.now, fin1) + comp2)


def test_link_is_fifo_too():
    env = fresh()
    env.step(3)
    busy_until = env.link_free["Cloud_Server"]
    t = env.task
    _, _, _, new_link_free, _ = estimate(t, "Cloud_Server", env.now, env.node_free, env.link_free)
    tx = t.kb * 8 / (LINKS["Cloud_Server"]["mbps"] * 1000)
    assert new_link_free == pytest.approx(max(env.now, busy_until) + tx)


# ---------------------------------------------------------------- reward
def test_fixed_reward_matches_equation():
    env = fresh(reward_weights=(0.5, 0.5, 1.0))
    t = env.task
    lat, ene, *_ = estimate(t, "Laptop_Fog", env.now, env.node_free, env.link_free)
    _, r, *_ = env.step(2)
    expected = -(0.5 * min(lat / t.sla, 10) + 0.5 * min(ene / E.E_REF, 10)) - (1.0 if lat > t.sla else 0.0)
    assert r == pytest.approx(expected)


def test_default_weights_are_0p7_0p3_1():
    env = EdgeFogEnv(10)
    assert (env.w_lat, env.w_ene, env.sla_pen) == (0.7, 0.3, 1.0)


def test_aw_reward_is_negative_and_bounded():
    env = fresh(reward_mode="aw")
    for _ in range(45):
        _, r, done, _, _ = env.step(env.action_space.sample())
        # four normalised weights times terms capped at 10 -> |r| <= 10
        assert -10.0 - 1e-9 <= r <= 0.0
        if done:
            break


# ---------------------------------------------------------------- episode and metrics
def test_episode_length_and_warmup():
    env = EdgeFogEnv(20, load="Light", warmup=5)
    env.reset(seed=3)
    steps, done, info = 0, False, {}
    while not done:
        _, _, done, _, info = env.step(1)
        steps += 1
    assert steps == 25 and len(env.records) == 25
    assert info["action_share"].sum() == pytest.approx(1.0)
    assert info["action_share"][1] == pytest.approx(1.0)  # every measured task went to node 1


def test_metric_definitions():
    env = EdgeFogEnv(60, load="Heavy")
    env.reset(seed=9)
    done, info = False, {}
    while not done:
        _, _, done, _, info = env.step(0)
    r = env.records
    arr = np.array([x[5] for x in r]); fin = np.array([x[6] for x in r]); viol = np.array([x[4] for x in r])
    makespan = fin.max() - arr.min()
    assert info["throughput_tps"] == pytest.approx(len(r) / makespan)
    assert info["goodput_tps"] == pytest.approx((~viol).sum() / makespan)
    assert info["sla_violation_pct"] == pytest.approx(viol.mean() * 100)
    assert info["latency_ms"] == pytest.approx(np.mean([x[2] for x in r]) * 1000)
    assert info["p99_ms"] >= info["p95_ms"] >= info["p50_ms"]


def test_ptx_sensitivity_leaves_local_tasks_unchanged():
    env = EdgeFogEnv(30)
    env.reset(seed=5)
    done, info = False, {}
    while not done:
        _, _, done, _, info = env.step(0)                # all local: no transmission at all
    for tag in E.PTX_SENSITIVITY:
        assert info[f"edge_energy_{tag}_j_per_task"] == pytest.approx(info["edge_energy_j_per_task"])


def test_task_classes_and_loads():
    assert TASK_TYPES == ["gas_emergency", "audio_mic", "vision_medium", "vision_heavy_ai", "batch_cloud_analytics"]
    assert E.LOADS == {"Light": 8.0, "Medium": 14.0, "Heavy": 20.0}
