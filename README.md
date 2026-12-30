# edgefog-dqn-reward-design

Simulator, schedulers, protocols, and results for DQN task scheduling in an Edge-Fog-Cloud system
(Z. M. Sheet and A. K. Younis, Northern Technical University, Mosul). The repository covers two stages:

1. **Backlog-guided DQN** (version 1.1): code and results of the manuscript *"Backlog-Guided Deep Q-Learning for Task
   Scheduling in Edge-Fog-Cloud Computing"*. See the next section.
2. **Reward design study** (version 1.0.0, archived on Zenodo): sixteen schedulers and controls. Everything from
   "Simulator and first stage" onwards describes that stage. Its trained DQNs are the baselines of stage 1.

## Backlog-guided DQN

| File (in `code/`) | Content |
|---|---|
| `guided_core.py` | state with the added busy time, and the action values: rule plus learned correction |
| `guided_dqn.py` | training of the guided DQN and its three ablations |
| `evaluate_guided.py`, `stats_guided.py` | test on episodes 90000-90029 and statistics |
| `kappa_guided.py`, `evaluate_kappa.py` | sensitivity to the backlog price, episodes 97000-97029 |
| `robustness_guided.py`, `decision_time_guided.py` | eleven further scenarios, episodes 95000-95029, and decision time |
| `calib_env.py`, `calibrated_parameters.json` | parameter set measured on real devices |
| `train_calibrated.py`, `run_calibrated.py`, `calibrated/calibrated_models.zip` | baseline DQNs trained with the measured parameters |
| `guided/guided_models.zip`, `guided/kappa_models.zip` | trained networks (80 and 60) with their validation history |
| `guided/results/` | per-episode results of every model, and the statistics |

The files `PROTOCOL_guided_2026-12-29.md`, `PROTOCOL_guided_robustness_2026-12-29.md`,
`PROTOCOL_guided_kappa_2026-12-29.md`, and `PROTOCOL_calibrated_2026-12-28.md` were written before the runs they describe.

Run inside `code/`. `models_n3/` holds the baseline models with the assumed parameters and comes from the Zenodo archive.
First unpack the three archives where they are; they create `guided/models/`, `guided/kappa_models/`, and `calibrated/models/`.

```
python guided_dqn.py --sim main --variant guided --seed 0 --out guided/models      # sim: main, cal; seeds 0-9
python evaluate_guided.py main models_n3 guided/models guided/results
python evaluate_guided.py cal calibrated/models guided/models guided/results
python stats_guided.py guided/results
```

In the policy labels, `Ablation: cost prior` is "no backlog term", `Ablation: features` is "no rule", and
`Ablation: features, lr` is "no rule, low rate" in the paper. `main` is the assumed and `cal` the measured parameter set.

## Simulator and first stage

The repository holds a small event-driven simulator of a four-node computing continuum: two
Raspberry Pi 4 boards (master and peer), a laptop fog node and a cloud server. A Gymnasium environment
wraps it, so that a scheduler can choose one node for each arriving IoT task. Sixteen schedulers are
trained or tuned and evaluated on the same task sequences. They include several DQN reward designs,
AW-DQN, PPO, tabular Q-learning, greedy rules and a genetic algorithm. Every number of that study can
be recomputed from the files here. The trained networks are in a separate Zenodo archive.

All hardware, power and network values in `code/edge_fog_env.py` are modelling assumptions. Measured values
are in `code/calibrated_parameters.json`.

## Layout

```
code/                 simulator, training, evaluation, statistics and figure scripts (run from here)
  edge_fog_env.py     environment: nodes, links, task classes, FIFO queues, reward, metrics
  scenarios.py        dynamic, mix, warm/congested start, horizon and trace scenarios; event_trace()
  baselines.py        rule-based schedulers
  trace_alibaba.py    trace-driven arrivals from the Alibaba cluster trace v2018
  data/               where the Alibaba excerpt goes (not redistributed, see data/README.md)
  models/             small models: tabular Q-tables, GA mapping, tuned configurations
  legacy/             scripts of earlier stages, kept for the record (not needed to reproduce)
results/              per-episode results of every policy and model, statistics, event traces
tests/                pytest suite (about 40 tests, a few seconds)
PROTOCOL_controls_2026-12-19.md   protocol of the DQN control experiments, written before training
```

## Install

Python 3.10 or newer. The versions below are the ones the test suite was last run with.

```
pip install -r requirements.txt
```

## Check the installation

```
cd tests
pytest -q
```

The suite checks the physics of one dispatch, the FIFO rule (start = max(arrival at node, node free)),
feature clipping, the reward formulas and the metric definitions. It also checks when each disturbance
starts and stops. It then re-runs several locked-test episodes of the rule-based policies and tabular
Q-learning and compares them with `results/final5_test_raw.csv` to six decimals. Two tests are skipped
unless the optional files are present: the DQN-AR check needs the Zenodo models, and the all-scenario
check needs the Alibaba excerpt.

## Names used in the code and in the paper

| Code tag / policy label | Paper name | Notes |
|---|---|---|
| `v_a`, "Variant A: AW reward + DQN settings (proposed)" | DQN-AR | adaptive reward, tuned DQN configuration |
| `dqn`, "DQN" | DQN-Def | fixed weights 0.7 / 0.3 / 1 |
| `dqn_w55` | DQN-Bal | fixed weights 0.5 / 0.5 / 1 (control) |
| `dqn_w91`, `dqn_b3` | DQN (0.9, 0.1, 1), DQN (0.7, 0.3, 3) | reward-weight controls |
| `dqn_coarse` | coarse-state DQN | 20-feature one-hot state (control) |
| `dqn_g0` | DQN, γ = 0 | myopic control |
| `awdqn` | AW-DQN | re-implementation of Sravan and Shaik (2026) |
| `ppo_tuned` | PPO | learning rate and network chosen on validation seeds |
| `v_b`, `v_c`, `dqn_mask` | — | development candidates, not run on the locked test |

## Seeds

| Use | Seeds |
|---|---|
| Training of deep models | 0–9 (tabular Q-learning: 0–4; PPO search run: 100) |
| Validation (checkpoint selection, heuristic tuning) | episodes 20000–20009 |
| Development (choice among variants A–C) | episodes 30000–30029 |
| Locked test 2 (all reported results) | episodes 40000–40029, Alibaba jitter seed 2027 |
| Bootstrap resampling | generator seed 2027 |

Episodes 10000–10029 were the test set of the first submission and are not used in the revision.
`legacy/final_eval.py` is an earlier pass over 30000–30029. Those seeds became development data
in stage 5, and locked test 2 was drawn at that point.

## Reproducing the results

All commands run inside `code/`. Where a time is given, it was measured on a 2-core cloud machine; the other times are rough.

| Step | Command | Output | Time |
|---|---|---|---|
| 1. Tune greedy rules | `python tune_heuristics.py` | `models/backlog_lambda.json` | about 2 min |
| 2. Genetic algorithm | `python ga_mapping.py` | `models/ga_mapping.json` | minutes |
| 3. Tabular Q-learning | `python train_qlearning.py` | `models/qlearning_seed*.npy` | minutes |
| 4. PPO search + training | `python tune_ppo.py` | `models/best_config_ppo.json`, PPO models | hours |
| 5. All deep models (12 tags × 10 seeds) | `python run_night3.py --no-eval` | `models_n3/` | about 3 min per model and core (120 models) |
| 6. Development run | `python stage5_dev.py` | `results_stage5_dev/raw.csv` | under 1 h |
| 7. Locked test 2 | `python final_eval5.py` | `results_final5/raw.csv` | 33 min |
| 8. Controls on locked test 2 | `python controls_eval5.py` | `results_controls5/raw.csv` | 29 min |
| 9. Statistics, family (a) | `python stats5.py ../results/final5_test_raw.csv` | `stats5_bootstrap.csv`, `stats5_friedman.csv`, `stats5_tost.csv` | under 1 min |
| 10. Statistics, family (b) | `python stats5_family_b.py ../results/final5_test_raw.csv ../results/controls5_test_raw.csv` | `stats5_controls_family_b.csv` | 15 s |
| 11. Mean ranks and Pareto sets | `python rank_methods.py ../results/final5_test_raw.csv ../results/controls5_test_raw.csv` | `ranks_12.csv`, `ranks_16.csv`, `pareto.csv` | seconds |
| 12. Event traces | `python make_event_trace.py` | `results_event_trace/*.csv` | seconds |
| 13. Figures 3 and 5–8 | `python make_result_figures.py ../results models_n3` | `figures/` | seconds |

You can skip steps 1–8 by using the stored results and the Zenodo models. With the stored CSV files,
steps 9–12 give byte-identical copies of the files in `results/`.

## Trained models (Zenodo)

`trained_models_and_logs.zip` on Zenodo contains `models_n3/`: for every tag and seed, the
selected checkpoint (`*_sel_seed*.zip`), the last checkpoint (`*_last_seed*.zip`) and the validation
cost of every checkpoint (`selection_*.json`). It also contains the training logs (`logs_n3/`).
Unpack it into `code/` to run steps 6–8, 12 and 13 without training.

## Alibaba trace

The trace-driven scenario uses the arrival times of the first 20,000 terminated tasks in
`batch_task.csv` of cluster-trace-v2018. That table is published by Alibaba at
https://github.com/alibaba/clusterdata. The excerpt is not copied here. `code/data/README.md`
explains how to rebuild it and gives its SHA-256 checksum.

## Citation

If you use this code, please cite the paper (details in `CITATION.cff` once it is published).

## License

MIT, see `LICENSE`. The Alibaba trace keeps the terms of its publisher.
