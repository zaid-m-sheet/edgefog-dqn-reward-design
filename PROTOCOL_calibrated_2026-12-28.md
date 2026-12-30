# Protocol of the measurement-calibrated scenario (fixed 28 December 2026, before any training)

**Purpose.** To test whether the findings of the main scenario depend on the assumed node, link, and energy parameters.

**What is known already.** All results of the main scenario. For the calibrated simulator, only runs of non-learning rules on pilot
episodes (seeds 70000-70029) and the tuning of the backlog weight on validation episodes. A 4,096-step smoke test (one seed, two
episodes, seeds 60000-60001) checked that the code runs; those models were deleted.

**Parameters.** `code/calibrated_parameters.json`: measured compute time per class and node, energy above idle on the two boards,
input sizes, and links. Transmit power stays assumed (1.3 W). Tasks of one class are identical. Queueing rules, state, rewards,
training code, and hyperparameters are unchanged; nothing is tuned again except the backlog weight.

**Loads.** The integer rates at which Greedy cost comes closest to its SLA violation in the main scenario (0.21, 3.24, 25.06%) on the
pilot episodes: 11, 17, and 23 tasks/s. Training rates follow the same rule as before (0.75 x light to 1.15 x heavy).

**Backlog weight.** Same grid and validation cost as before: kappa = 8 is chosen again.

**Methods.** DQN-Def, DQN-Bal, DQN-AR, AW-DQN, DQN with gamma = 0: ten seeds (0-9), 200,000 steps, checkpoint selection on validation
seeds 20000-20009. Rules: Backlog-aware, Deadline-feasible, Greedy cost, Greedy EFT, Static type rule. Not repeated: PPO, tabular
Q-learning, coarse state, the two other weightings, GA.

**Test.** New episodes, seeds 50000-50029, 300 tasks, three loads, run once. All seeds are reported.

**Analysis.** Two-level paired bootstrap (10,000 resamples), metrics SLA violation, mean latency, and edge energy, Holm adjustment over the
five comparisons of each load and metric: gamma = 0 vs DQN-Def; DQN-Bal vs DQN-Def; DQN-AR vs DQN-Bal; DQN-AR vs AW-DQN; DQN-AR vs Backlog-aware.

**Findings under test and when they are said to hold**
1. Discount: gamma = 0 has a higher SLA violation than DQN-Def at heavy load (adjusted p < 0.05).
2. Reward balance: DQN-Bal uses less edge energy than DQN-Def at all three loads (adjusted p < 0.05).
3. Adaptivity: DQN-AR and DQN-Bal do not differ significantly in SLA violation and stay within 1 pp at every load.
4. Simple rule: at heavy load, Backlog-aware is within 1 pp of the best fixed- or adaptive-weight DQN, or better.

Every outcome is reported, including findings that do not hold.
