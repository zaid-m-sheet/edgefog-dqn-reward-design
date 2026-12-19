"""
Night 3 launcher: trains 4 algorithms x 10 seeds with train_night3.py, several jobs
side by side (one CPU thread each), then runs evaluate_night3.py alone (so the
decision times are not disturbed by other jobs).

python run_night3.py                    # full run
python run_night3.py --workers 2        # fewer jobs at once (slower computer)
python run_night3.py --smoke            # 2-minute check that everything runs

* Resumable: run it again after a crash, shutdown or closed window; finished jobs are skipped.
* Keeps Windows from going to sleep BY ITSELF while it runs (closing the lid still
  sleeps the computer; that only pauses the work, which continues when it wakes up).
"""
import argparse
import ctypes
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

p = argparse.ArgumentParser()
p.add_argument("--workers", type=int, default=0, help="jobs at once (default: half the CPU cores, 1-4)")
p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
p.add_argument("--smoke", action="store_true")
ALGOS = ["ppo_tuned", "awdqn", "dqn_mask", "dqn", "dqn_g0", "dqn_coarse", "dqn_w55", "dqn_w91", "dqn_b3", "v_a", "v_b", "v_c"]
p.add_argument("--no-eval", action="store_true")
p.add_argument("--algos", nargs="+", default=ALGOS, choices=ALGOS)
args = p.parse_args()

if args.smoke:
    steps, every, mdir, ldir, out, seeds, eps = 4096, 2048, "models_n3_smoke", "logs_n3_smoke", "results_n3_smoke", [0], 1
else:
    steps, every, mdir, ldir, out, seeds, eps = 200_000, 20_000, "models_n3", "logs_n3", "results_n3", args.seeds, 30
workers = args.workers or max(1, min(4, (os.cpu_count() or 2) // 2))

if os.name == "nt":                         # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no automatic sleep
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
os.makedirs(ldir, exist_ok=True)
# longest jobs first so the workers finish together
jobs = [(a, s) for s in seeds for a in args.algos]
print(f"Night 3: {len(jobs)} training jobs, {workers} at a time "
      f"(CPU cores: {os.cpu_count()}). Logs per job in {ldir}/", flush=True)
t0 = time.time()
failed = []


def run(job):
    algo, seed = job
    log = os.path.join(ldir, f"{algo}_seed{seed}.txt")
    cmd = [sys.executable, "-u", "train_night3.py", "--algo", algo, "--seed", str(seed), "--steps", str(steps),
           "--eval-every", str(every), "--models-dir", mdir, "--logs-dir", ldir]
    with open(log, "a", encoding="utf-8") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    last = open(log, encoding="utf-8").read().strip().splitlines()[-1:] or [""]
    status = "OK " if rc == 0 else "ERR"
    print(f"[{status}] {algo:9s} seed {seed}  {last[0][:110]}   [{(time.time() - t0) / 60:.0f} min]", flush=True)
    if rc != 0:
        failed.append((algo, seed, log))


with ThreadPoolExecutor(max_workers=workers) as ex:
    list(ex.map(run, jobs))
if failed:
    print("\nSome training jobs FAILED - see these logs, then run this file again:", flush=True)
    for a, s, log in failed:
        print("  ", log, flush=True)
    sys.exit(1)

if args.no_eval:
    print("Training finished (no evaluation).", flush=True); sys.exit(0)
print(f"\nTraining finished in {(time.time() - t0) / 60:.0f} min. Evaluation starts (one job only) ...", flush=True)
rc = subprocess.call([sys.executable, "-u", "evaluate_night3.py", "--episodes", str(eps), "--models-dir", mdir,
                      "--out", out], env=dict(os.environ, PYTHONIOENCODING="utf-8"))
if rc != 0:
    print("Evaluation FAILED - run this file again (finished parts are kept).", flush=True)
    sys.exit(1)
print(f"\n===== NIGHT 3 DONE in {(time.time() - t0) / 60:.0f} min =====", flush=True)
