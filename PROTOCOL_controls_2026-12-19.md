# Protocol addition (fixed 2026-12-19 15:40, before any training)
Purpose: reviewer 2 comments 2.2 (reward weights, matched training seeds) and 2.4 (coarse observation control).
Their night-3 models were lost in the workspace restart and were never evaluated on the locked test 2.
- Retrain dqn_w55 (0.5,0.5,1), dqn_w91 (0.9,0.1,1), dqn_b3 (0.7,0.3,3), dqn_coarse: seeds 0-9 each,
  same script (train_night3.py), 200k steps, checkpoint every 20k chosen on validation seeds 20000-20009
  with the fixed-weight cost, same torch 2.16 / SB3 2.9.2 as the other final models.
- Evaluate on locked test 2 (seeds 40000-40029, jitter 2027) with the same code as final_eval5.py,
  all 13 scenarios.
- These are CONTROLS only. They cannot become the proposed method and change no earlier decision.
  Results are reported whatever they are; all 10 seeds published.
- Disclosure: locked test 2 results of the other 12 methods were already seen when this was fixed.
