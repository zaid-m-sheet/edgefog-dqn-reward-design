"""Per-task event traces across the disturbance boundaries (tasks 90-109 and 190-209),
one episode of locked test 2 (seed 40000), medium load.

Writes five CSV files to results_event_trace/:
  wan_proposed_seed40000.csv        DQN-AR (training seed 0), WAN degradation
  fog_proposed_seed40000.csv        DQN-AR (training seed 0), fog CPU contention
  wan_greedycost_seed40000.csv      Greedy cost, WAN degradation
  fog_greedycost_seed40000.csv      Greedy cost, fog CPU contention
  wan_forced_cloud_boundary_seed40000.csv
                                    DQN-AR, but tasks 96-103 and 196-203 are forced to the
                                    cloud, so the cloud link is busy when the WAN parameters
                                    change; used to check FIFO service (Eq. 2) at recovery.

Usage (from this folder, after the models are in models_n3/):  python make_event_trace.py
"""
import os

from stable_baselines3 import DQN

import scenarios as S
from baselines import HEURISTICS, NEW_HEURISTICS

OUT, SEED = "results_event_trace", 40_000
os.makedirs(OUT, exist_ok=True)
H = dict(HEURISTICS); H.update(NEW_HEURISTICS)
model = DQN.load(os.path.join("models_n3", "v_a_sel_seed0.zip"), device="cpu")


def proposed(env, st):
    return int(model.predict(env._obs(), deterministic=True)[0])


def greedy_cost(env, st):
    return int(H["Greedy cost"](env, {}))


def forced_cloud(env, st):
    tid = env.task.tid
    return 3 if (96 <= tid < 104 or 196 <= tid < 204) else proposed(env, st)


for tag, scen in [("wan", "WAN degradation"), ("fog", "Fog CPU contention")]:
    S.event_trace(proposed, os.path.join(OUT, f"{tag}_proposed_seed{SEED}.csv"), scen, SEED)
    S.event_trace(greedy_cost, os.path.join(OUT, f"{tag}_greedycost_seed{SEED}.csv"), scen, SEED)
S.event_trace(forced_cloud, os.path.join(OUT, f"wan_forced_cloud_boundary_seed{SEED}.csv"), "WAN degradation", SEED,
              rows=((94, 106), (194, 206)))
print("event traces written to", OUT)
