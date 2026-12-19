@echo off
chcp 65001 >nul
echo ===== NIGHT 1 (about 7 hours): PPO search + AW-DQN + DQN gamma=0 + DQN coarse + 2 shaping seeds =====
echo Progress is written to night1_log.txt. Do not close this window. Disable sleep mode first.
(
echo ===== 1/5 tune_ppo.py =====
python -u tune_ppo.py || goto :error
echo ===== 2/5 AW-DQN =====
python -u train_variants.py --variant awdqn || goto :error
echo ===== 3/5 DQN gamma = 0 =====
python -u train_variants.py --variant g0 || goto :error
echo ===== 4/5 DQN coarse state =====
python -u train_variants.py --variant coarse || goto :error
echo ===== 5/5 DQN + shaping, seeds 3 and 4 =====
python -u train_dqn.py --shaping --seeds 3 4 || goto :error
echo ===== NIGHT 1 DONE =====
) > night1_log.txt 2>&1
type night1_log.txt
pause
goto :eof
:error
echo ===== STOPPED: an error happened in the step above =====
type night1_log.txt
pause
