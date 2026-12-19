@echo off
chcp 65001 >nul
echo ===== NIGHT 2 (about 7 hours): reward-weight variants + full evaluation =====
echo Progress is written to night2_log.txt. Do not close this window. Disable sleep mode first.
(
echo ===== 1/5 DQN w = 0.5, 0.5, 1 =====
python -u train_variants.py --variant w55 || goto :error
echo ===== 2/5 DQN w = 0.9, 0.1, 1 =====
python -u train_variants.py --variant w91 || goto :error
echo ===== 3/5 DQN w = 0.7, 0.3, 3 =====
python -u train_variants.py --variant b3 || goto :error
echo ===== 4/5 tune_heuristics.py =====
python -u tune_heuristics.py || goto :error
echo ===== 5/5 evaluate_v3.py =====
python -u evaluate_v3.py || goto :error
echo ===== NIGHT 2 DONE =====
) > night2_log.txt 2>&1
type night2_log.txt
pause
goto :eof
:error
echo ===== STOPPED: an error happened in the step above =====
type night2_log.txt
pause
