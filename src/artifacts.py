"""Run-local artifact ownership and optional profiling."""
from pathlib import Path
from uuid import uuid4
import json


def reserve_run_directory(path=None, *, use_dp=False, seed=42):
    """Reserve a fresh or empty directory; never overwrite a previous run."""
    if path is None:
        kind = "dp" if use_dp else "fedavg"
        path = Path("results/stage7/runs") / f"{kind}_seed{seed}_{uuid4().hex}"
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}. Choose a fresh --output-dir.")
    # Exclusive creation also prevents concurrent writers claiming the same directory.
    with (path / ".run_reserved").open("x", encoding="utf-8") as marker:
        marker.write("Reserved for one experiment.\n")
    return str(path)


def append_profile(out_dir, record):
    """No filesystem side effects unless a run directory is explicitly supplied."""
    if out_dir is None:
        return
    path = Path(out_dir) / "profiling"
    path.mkdir(parents=True, exist_ok=True)
    with (path / "timings.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
