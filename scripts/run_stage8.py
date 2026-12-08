"""Execute a predeclared Stage 8 experiment profile, fail closed on bad evidence."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.stage8_experiments import experiment_plan, validate_configuration, aggregate_pairs
from src.matched import validate_run, compare_matched_runs
from src.artifacts import reserve_run_directory


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def command(run, output):
    cmd = [sys.executable, str(ROOT / "scripts/run_federated.py"),
           "--partition-mode", run["partition_mode"], "--quantity-ratio", str(run["quantity_ratio"]),
           "--seed", str(run["seed"]), "--rounds", str(run["rounds"]), "--output-dir", str(output)]
    if run["alpha"] is not None:
        cmd += ["--alpha", str(run["alpha"])]
    if run["full"]:
        cmd += ["--full"]
    if run["control_id"] is not None:
        cmd += ["--enable-dp", "--target-epsilon", str(run["target_epsilon"]), "--C", "1.0"]
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true", help="Without this flag, print plan only.")
    args = parser.parse_args()
    plan = experiment_plan(args.profile)
    print(f"Profile {args.profile}: {len(plan)} training runs, {sum(r['rounds'] for r in plan)} federation rounds.")
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return
    out = Path(reserve_run_directory(args.output_dir or ROOT / "results/stage8" /
                                     f"{args.profile}_{uuid4().hex}")).resolve()
    write_json(out / "plan.json", plan)
    print(f"Experiment directory: {out}", flush=True)
    summaries = {}
    pairs = []
    for i, run in enumerate(plan, 1):
        print(f"[{i}/{len(plan)}] {run['id']} {run['partition_mode']} seed={run['seed']}", flush=True)
        run_dir = out / run["id"]
        subprocess.run(command(run, run_dir), check=True, cwd=ROOT)
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        validate_configuration(summary, run)
        validate_run(summary, private=run["control_id"] is not None)
        summaries[run["id"]] = summary
        if run["control_id"] is not None:
            pair = compare_matched_runs(summaries[run["control_id"]], summary)
            pairs.append(pair)
            write_json(out / "pairs_partial.json", pairs)
    expected_pairs = sum(r["control_id"] is not None for r in plan)
    if len(pairs) != expected_pairs:
        raise RuntimeError("Incomplete paired experiment matrix.")
    aggregate = aggregate_pairs(pairs, {r["seed"] for r in plan})
    write_json(out / "pairs.json", pairs)
    write_json(out / "aggregate.json", aggregate)
    with (out / "aggregate.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(aggregate[0]))
        writer.writeheader()
        writer.writerows(aggregate)
    write_json(out / "completion.json", {"status": "Success", "profile": args.profile,
                                       "runs": len(plan), "pairs": len(pairs), "groups": len(aggregate)})
    print(f"PASS: {len(plan)} runs, {len(pairs)} matched pairs, {len(aggregate)} complete groups.")
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
