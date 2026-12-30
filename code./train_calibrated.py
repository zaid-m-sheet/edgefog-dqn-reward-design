"""train_night3.py, unchanged, in the measurement-calibrated simulator (same arguments).
python train_calibrated.py --algo dqn --seed 0 --models-dir calibrated/models --logs-dir calibrated/logs"""
import os
import runpy

import calib_env  # noqa: F401  (replaces the assumed parameters before anything else is imported)

runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_night3.py"), run_name="__main__")
