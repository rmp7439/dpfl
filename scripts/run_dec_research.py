"""Run and analyze matched December research experiments; dry run by default."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.artifacts import reserve_run_directory

METHODS=("fedavg","fedprox","shared","client_calibrated")
MATCH=("seed","partition_mode","alpha","quantity_ratio","full","rounds","C","batch_size",
       "local_epochs","learning_rate","train_selection_hash","test_selection_hash","partition_hash","initial_model_hash")


def plan(profile):
    settings=[("dirichlet",.1,1.),("balanced_dirichlet",.1,1.),("quantity_skew",.1,5.)]
    seeds=(42,43) if profile=="pilot" else (42,43,44)
    targets=(4.,) if profile=="pilot" else (2.,4.,8.)
    if profile=="full":
        settings += [("balanced_dirichlet",1.,1.),("quantity_skew",.1,1.)]
    rows=[]
    for group,((mode,alpha,ratio),seed) in enumerate(itertools.product(settings,seeds)):
        for method in METHODS:
            for target in targets if method in METHODS[2:] else (None,):
                rows.append(dict(group=group,method=method,seed=seed,partition_mode=mode,
                    alpha=alpha,quantity_ratio=ratio,target=target,rounds=2 if profile=="pilot" else 15,
                    full=profile=="full",id=f"g{group:03d}_{method}_{target}"))
    return rows


def save(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def cmd(row,path):
    args=[sys.executable,str(ROOT/"scripts/run_research.py"),"--public-cifar-research",
          "--method",row["method"],"--seed",str(row["seed"]),"--partition-mode",row["partition_mode"],
          "--alpha",str(row["alpha"]),"--quantity-ratio",str(row["quantity_ratio"]),
          "--rounds",str(row["rounds"]),"--output-dir",str(path)]
    if row["target"] is not None:
        args += ["--target-epsilon",str(row["target"]),"--clipping-diagnostics"]
    if row["full"]:
        args.append("--full")
    return args


def validate(row,s):
    if s["status"]!="Success" or s["method"]!=row["method"] or s["seed"]!=row["seed"]:
        raise ValueError("Unexpected run")
    for key in ("partition_mode","quantity_ratio","full","rounds"):
        if s[key]!=row[key]:
            raise ValueError(f"Unexpected {key}")
    if s["alpha"]!=(None if row["partition_mode"]=="quantity_skew" else row["alpha"]):
        raise ValueError("Unexpected alpha")
    if len(s["history"])!=row["rounds"] or not 0<=s["final_accuracy"]<=100:
        raise ValueError("Incomplete accuracy history")
    if s["target_epsilon"]!=row["target"]:
        raise ValueError("Unexpected target")
    if row["target"] is not None and not 0<=s["epsilon"]<=row["target"]+1e-10:
        raise ValueError("Accountant target exceeded")
    if s["privacy_status"]!="public_data_diagnostic_only_not_private":
        raise ValueError("Unexpected privacy status")


def compare(rows,summaries):
    comparisons=[]
    for row in rows:
        if row["method"]!="client_calibrated":
            continue
        group=[r for r in rows if r["group"]==row["group"]]
        lookup=lambda method,target: summaries[next(r["id"] for r in group if r["method"]==method and r["target"]==target)]
        candidate=lookup("client_calibrated",row["target"])
        shared=lookup("shared",row["target"])
        control=lookup("fedavg",None)
        prox=lookup("fedprox",None)
        for s in (shared,control,prox):
            for key in MATCH:
                if s[key]!=candidate[key]:
                    raise ValueError(f"Unmatched comparison: {key}")
        comparisons.append(dict(seed=row["seed"],partition_mode=row["partition_mode"],
            alpha=candidate["alpha"],quantity_ratio=row["quantity_ratio"],target_epsilon=row["target"],
            fedavg_accuracy=control["final_accuracy"],fedprox_accuracy=prox["final_accuracy"],
            shared_accuracy=shared["final_accuracy"],candidate_accuracy=candidate["final_accuracy"],
            candidate_gain_pp=candidate["final_accuracy"]-shared["final_accuracy"],
            shared_epsilon=shared["epsilon"],candidate_epsilon=candidate["epsilon"],
            shared_drift=shared["history"][-1]["drift"]["weighted_drift_rms"],
            candidate_drift=candidate["history"][-1]["drift"]["weighted_drift_rms"]))
    return comparisons


def aggregate(pairs,seeds):
    groups={}
    for p in pairs:
        key=tuple(p[k] for k in ("partition_mode","alpha","quantity_ratio","target_epsilon"))
        groups.setdefault(key,[]).append(p)
    out=[]
    for key,rows in groups.items():
        if len(rows)!=len(seeds) or {r["seed"] for r in rows}!=set(seeds):
            raise ValueError("Incomplete seed group")
        record=dict(zip(("partition_mode","alpha","quantity_ratio","target_epsilon"),key),n=len(rows))
        for field in ("fedavg_accuracy","fedprox_accuracy","shared_accuracy","candidate_accuracy",
                      "candidate_gain_pp","shared_epsilon","candidate_epsilon","shared_drift","candidate_drift"):
            vals=[r[field] for r in rows]
            if not all(math.isfinite(v) for v in vals):
                raise ValueError("Nonfinite result")
            record[field+"_mean"]=statistics.mean(vals)
            record[field+"_sample_sd"]=statistics.stdev(vals)
        out.append(record)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",choices=("pilot","full"),default="pilot")
    p.add_argument("--execute",action="store_true")
    p.add_argument("--output-dir",type=Path)
    a=p.parse_args()
    rows=plan(a.profile)
    print(f"{len(rows)} runs; {sum(r['rounds'] for r in rows)} rounds")
    if not a.execute:
        print(json.dumps(rows,indent=2))
        return
    if a.output_dir is None:
        p.error("Execution requires a fresh --output-dir")
    out=Path(reserve_run_directory(a.output_dir)).resolve()
    save(out/"plan.json",rows)
    summaries={}
    for i,row in enumerate(rows,1):
        print(f"[{i}/{len(rows)}] {row['id']}",flush=True)
        path=out/row["id"]
        subprocess.run(cmd(row,path),cwd=ROOT,check=True)
        s=json.loads((path/"summary.json").read_text(encoding="utf-8"))
        validate(row,s)
        summaries[row["id"]]=s
    pairs=compare(rows,summaries)
    groups=aggregate(pairs,{r["seed"] for r in rows})
    save(out/"comparisons.json",pairs)
    save(out/"aggregate.json",groups)
    with (out/"aggregate.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(groups[0]));w.writeheader();w.writerows(groups)
    save(out/"completion.json",dict(status="Success",runs=len(rows),comparisons=len(pairs),groups=len(groups)))
    print("Completed research suite:",out)


if __name__=="__main__":
    main()
