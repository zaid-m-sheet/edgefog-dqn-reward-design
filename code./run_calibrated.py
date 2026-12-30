"""Trains the 50 models of the calibrated scenario and evaluates them. Resumable: finished models are skipped.
python run_calibrated.py --workers 2          python run_calibrated.py --smoke   (2-minute check)"""
import argparse
import ctypes
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

p = argparse.ArgumentParser()
p.add_argument("--workers", type=int, default=2)
p.add_argument("--smoke", action="store_true")
a = p.parse_args()
os.chdir(os.path.dirname(os.path.abspath(__file__)))
root = "calibrated_smoke" if a.smoke else "calibrated"
steps, every, seeds = (4096, 2048, [0]) if a.smoke else (200_000, 20_000, range(10))
if os.name == "nt":                                  # no automatic sleep while this runs
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
os.makedirs(f"{root}/logs", exist_ok=True)
jobs = [(t, s) for s in seeds for t in ("awdqn", "dqn", "dqn_w55", "v_a", "dqn_g0")]
t0, failed, done = time.time(), [], []
print(f"{len(jobs)} models, {a.workers} at a time", flush=True)


def run(j):
    tag, s = j
    log = f"{root}/logs/{tag}_seed{s}.txt"
    with open(log, "a", encoding="utf-8") as f:
        rc = subprocess.call([sys.executable, "-u", "train_calibrated.py", "--algo", tag, "--seed", str(s), "--steps", str(steps), "--eval-every", str(every),
                              "--models-dir", f"{root}/models", "--logs-dir", f"{root}/logs"], stdout=f, stderr=subprocess.STDOUT, env=env)
    done.append(j)
    if rc:
        failed.append(log)
    print(f"{len(done):2d}/{len(jobs)}  {'OK ' if rc == 0 else 'ERROR'} {tag} seed {s}   {(time.time() - t0) / 60:.0f} min", flush=True)


with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(run, jobs))
if failed:
    sys.exit("FAILED, see: " + ", ".join(failed) + "\nRun this file again: finished models are skipped.")
extra = ["--seed0", "60000", "--episodes", "2", "--expect", "1"] if a.smoke else []
if subprocess.call([sys.executable, "-u", "evaluate_calibrated.py", "--models-dir", f"{root}/models", "--out", f"{root}/results", *extra], env=env):
    sys.exit("EVALUATION FAILED")
print("SMOKE TEST PASSED" if a.smoke else f"ALL DONE in {(time.time() - t0) / 60:.0f} min", flush=True)
