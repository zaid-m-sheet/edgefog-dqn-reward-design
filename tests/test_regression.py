"""Regression tests: re-running a few episodes of locked test 2 (seeds 40000-40029) must give
exactly the values stored in results/final5_test_raw.csv (printed with six decimals).
Rule-based policies and tabular Q-learning need nothing else; the DQN check needs the
trained models (Zenodo archive) unpacked into code/models_n3/ and is skipped otherwise."""
import glob
import os

import numpy as np
import pandas as pd
import pytest

from edge_fog_env import EdgeFogEnv
from conftest import RESULTS

COLS = ["sla_violation_pct", "latency_ms", "p99_ms", "edge_energy_j_per_task", "goodput_tps",
        "share_Pi4_Master", "share_Cloud_Server"]
RAW = pd.read_csv(os.path.join(RESULTS, "final5_test_raw.csv"))


def episode(policy, load, e):
    env = EdgeFogEnv(300, load=load)
    env.reset(seed=40_000 + e)
    done, info = False, {}
    while not done:
        _, _, done, _, info = env.step(policy(env))
    share = info.pop("action_share")
    info.update({f"share_{k}": float(s) for k, s in zip(["Pi4_Master", "Pi4_Peer", "Laptop_Fog", "Cloud_Server"], share)})
    return info


def stored(policy, model, load, e):
    r = RAW[(RAW.scenario == "main") & (RAW.policy == policy) & (RAW.model == model)
            & (RAW.load == load) & (RAW.episode == e)]
    assert len(r) == 1
    return r.iloc[0]


def check(info, row):
    for c in COLS:
        assert float(f"{info[c]:.6f}") == pytest.approx(row[c], abs=1e-6), c


@pytest.mark.parametrize("name", ["Greedy cost", "Backlog-aware greedy", "Deadline-feasible min-energy",
                                  "Greedy EFT", "Static type rule"])
@pytest.mark.parametrize("load,e", [("Light", 0), ("Medium", 7), ("Heavy", 29)])
def test_rule_based_policies_reproduce(name, load, e):
    from baselines import HEURISTICS, NEW_HEURISTICS
    H = dict(HEURISTICS); H.update(NEW_HEURISTICS)
    check(episode(lambda env: int(H[name](env, {})), load, e), stored(name, "rule", load, e))


def test_tabular_q_learning_reproduces():
    from train_qlearning import discretize
    Q = np.load(os.path.join("models", "qlearning_seed0.npy"))
    info = episode(lambda env: int(np.argmax(Q[discretize(env._obs())])), "Medium", 3)
    check(info, stored("Q-learning (tabular)", "qlearning_seed0.npy", "Medium", 3))


@pytest.mark.skipif(not glob.glob(os.path.join(os.path.dirname(__file__), os.pardir, "code", "models_n3", "v_a_sel_seed0.zip")),
                    reason="trained models not unpacked into code/models_n3/")
def test_dqn_ar_reproduces():
    from stable_baselines3 import DQN
    m = DQN.load(os.path.join("models_n3", "v_a_sel_seed0.zip"), device="cpu")
    info = episode(lambda env: int(m.predict(env._obs(), deterministic=True)[0]), "Heavy", 0)
    check(info, stored("Variant A: AW reward + DQN settings (proposed)", "v_a_sel_seed0.zip", "Heavy", 0))
