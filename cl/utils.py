"""Small helpers: seeding, device, timing, and JSON run logs."""

import contextlib
import json
import os
import random
import time

import numpy as np
import torch

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@contextlib.contextmanager
def timer(label: str):
    t0 = time.time()
    yield
    print(f"[timer] {label}: {time.time() - t0:.1f}s")


def gpu_mem() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    return f"{torch.cuda.max_memory_allocated() / 1e9:.1f}GB peak"


class RunLog:
    """Collects everything one experiment produced, then writes results/<name>.json.

    The important field is `matrix`: matrix[i][j] is the accuracy on task j after
    finishing training stage i. Every metric in the video is derived from it.
    """

    def __init__(self, name: str, method: str, tasks, config=None):
        self.name = name
        self.data = {
            "name": name,
            "method": method,
            "tasks": list(tasks),
            "config": config or {},
            "matrix": [],
            "stages": [],
            "extra": {},
        }

    def add_stage(self, stage: int, trained_task: str, accs: dict, loss=None):
        row = [float(accs[t]) for t in self.data["tasks"]]
        self.data["matrix"].append(row)
        self.data["stages"].append(
            {"stage": stage, "trained_task": trained_task, "accs": accs, "train_loss": loss}
        )
        return row

    def set(self, key, value):
        self.data["extra"][key] = value

    def save(self, results_dir: str = RESULTS_DIR) -> str:
        os.makedirs(results_dir, exist_ok=True)
        path = os.path.join(results_dir, f"{self.name}.json")
        with open(path, "w") as f:
            json.dump(self.data, f, indent=2)
        print(f"[runlog] wrote {path}")
        return path


def load_run(name: str, results_dir: str = RESULTS_DIR) -> dict:
    with open(os.path.join(results_dir, f"{name}.json")) as f:
        return json.load(f)
