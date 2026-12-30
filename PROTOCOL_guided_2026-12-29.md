# Confirmatory protocol: guided DQN (fixed 29 December 2026, before the runs below)

**Known already.** Main and calibrated scenario results, and development runs (seeds 30000-30029) in which guided DQN was chosen among
two completed variants (default and balanced reward) and had the lowest mean SLA violation over six settings (3.77% against 4.67% for AW-DQN).
The four extra state features and the changed learning rate and exploration of guided DQN were never separated from its rule.

**Method.** Q(s,a) = -(0.7 L + 0.3 E + 1[late] + kappa x added busy time of node and link) + f(s,a), kappa = 8 (value tuned earlier for the
backlog-aware rule), f = network 64-64 with a last layer scaled by 0.01. Default reward, gamma 0.95, configuration A except learning rate 3e-4 and
exploration 0.1 -> 0.02. State = 23 features + added busy time per node. 200,000 steps, seeds 0-9, checkpoint selection (including step 0) on
validation seeds 20000-20009.

**Ablations (same seeds and budget).** (a) features: no rule, 27 features, configuration A; (b) features-lr: no rule, 27 features, learning rate 3e-4;
(c) cost prior: rule without the queue term (kappa = 0), otherwise as guided DQN.

**Test.** New locked episodes 90000-90029, main (8/14/20) and calibrated (11/17/23) simulators, once per method. Methods: guided DQN, the three
ablations, DQN-Def, DQN-Bal, DQN-AR, AW-DQN, DQN gamma = 0 (existing ten models), Backlog-aware, Deadline-feasible, Greedy cost, Greedy EFT.

**Primary outcome.** Mean SLA violation over the six settings. Guided DQN is said to be better than a method if the two-level bootstrap interval of
the difference excludes 0 after Holm adjustment over the twelve comparisons.
**Secondary.** SLA per setting (difference to the best method), latency, edge energy, gas misses. All are reported whatever the result.
