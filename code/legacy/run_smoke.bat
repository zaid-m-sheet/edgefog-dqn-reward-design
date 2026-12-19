@echo off
chcp 65001 >nul
echo ===== SMOKE TEST (about 15 minutes) - checks that every new script runs =====
echo Output is also saved in smoke_output.txt
(
echo ===== 1/4 train_variants.py, 2,000 steps per variant =====
for %%V in (awdqn g0 coarse w55 w91 b3) do python -u train_variants.py --variant %%V --seeds 0 --steps 2000 --models-dir models_smoke --logs-dir logs_smoke || goto :error
echo ===== 2/4 tune_ppo.py, tiny =====
python -u tune_ppo.py --steps 2048 --final-steps 2048 --seeds 0 --models-dir models_smoke --logs-dir logs_smoke || goto :error
echo ===== 3/4 tune_heuristics.py =====
python -u tune_heuristics.py || goto :error
echo ===== 4/4 evaluate_v3.py, 1 episode =====
python -u evaluate_v3.py --episodes 1 --models-dirs models models_smoke --out results_smoke || goto :error
echo ===== SMOKE TEST PASSED =====
) > smoke_output.txt 2>&1
type smoke_output.txt
pause
goto :eof
:error
echo ===== STOPPED: an error happened in the step above =====
type smoke_output.txt
pause
