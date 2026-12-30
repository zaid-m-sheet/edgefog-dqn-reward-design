# Sensitivity of guided DQN to the backlog price kappa (fixed 29 December 2026, before these runs)

Exploratory. The published setting stays kappa = 8 whatever the result; nothing is selected from these runs.
Training: guided DQN exactly as in PROTOCOL_guided_2026-12-29.md (guided_dqn.py), with kappa = 2, 4, and 16 instead of 8; both simulators, seeds 0-9,
200,000 steps, same validation and checkpoint selection (step 0 included). The ten existing kappa = 8 and kappa = 0 (cost prior) models are reused.
Test: new episodes 97000-97029, three loads, both simulators, once. Compared: guided DQN and the Backlog-aware rule at the same kappa (0, 2, 4, 8, 16),
and AW-DQN for reference. Reported: mean SLA violation over the six settings and per simulator for every kappa, with a two-level bootstrap interval of
guided minus rule at the same kappa, and the number of runs that select step 0.
