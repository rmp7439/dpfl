"""Generate a Markdown evidence report from a completed December suite."""
import argparse
import json
from pathlib import Path
import math


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    load=lambda name: json.loads((a.directory/name).read_text(encoding="utf-8"))
    completion=load("completion.json")
    plan=load("plan.json")
    pairs=load("comparisons.json")
    groups=load("aggregate.json")
    if completion["status"]!="Success" or completion["runs"]!=len(plan) or completion["comparisons"]!=len(pairs) or completion["groups"]!=len(groups):
        raise ValueError("Incomplete evidence")
    if not groups or sum(g["n"] for g in groups)!=len(pairs):
        raise ValueError("Inconsistent group counts")
    lines=["# December research evidence report","",
           f"Completed runs: {len(plan)}; matched comparisons: {len(pairs)}.","",
           "All values are descriptive results on public CIFAR-10. Accountant estimates are conditional, not transcript privacy guarantees.","",
           "| Partition | Alpha | Quantity ratio | Target epsilon | Seeds (n) | Shared accuracy (%) | Client-calibrated accuracy (%) | Paired gain (pp), mean ± SD |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g in groups:
        nums=[g[k] for k in ("shared_accuracy_mean","candidate_accuracy_mean","candidate_gain_pp_mean","candidate_gain_pp_sample_sd")]
        if not all(math.isfinite(v) for v in nums):
            raise ValueError("Nonfinite evidence")
        lines.append(f"| {g['partition_mode']} | {g['alpha']} | {g['quantity_ratio']} | {g['target_epsilon']} | {g['n']} | {nums[0]:.2f} | {nums[1]:.2f} | {nums[2]:.2f} ± {nums[3]:.2f} |")
    lines += ["","## Interpretation constraints","",
              "- Paired gains are not significance tests or confidence intervals.",
              "- Results from the separate sequential simulator must not be pooled with Flower runs.",
              "- Clipping and drift diagnostics expose public benchmark training information.",
              "- Client-calibrated noise is a candidate baseline; novelty and causal effects require literature and further experiments.",
              "- No generalization beyond the executed configuration is established.",""]
    with a.output.open("x",encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__=="__main__":
    main()
