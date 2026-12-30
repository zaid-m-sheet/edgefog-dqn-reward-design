# Robustness runs of guided DQN (fixed 29 December 2026, after the locked test of PROTOCOL_guided_2026-12-29.md and before these runs)

Exploratory: no hypothesis test. Purpose: to see whether the ranking of the locked test holds outside the main scenario.
Models: the ten main-simulator models of each method, unchanged; nothing is trained or tuned. Episodes: new seeds 95000-95029.
Methods: guided DQN, Backlog-aware, AW-DQN, DQN-Bal, DQN-Def, PPO, Deadline-feasible, Greedy cost.
Scenarios (scenarios.py): main at three loads (gives PPO a reference), WAN degradation, fog CPU contention, bursty arrivals, sensor-heavy
mix, vision-heavy mix, warm start heavy, congested start heavy, 1,000 tasks medium, Alibaba trace at three loads (odd windows, jitter seed 2028).
Reported: SLA violation of every method and scenario, whatever the result; share of decisions in which guided DQN differs from the
Backlog-aware rule; decision time of guided DQN, AW-DQN, and the rule on one CPU core.
