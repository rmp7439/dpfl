"""Analyze existing Stage 8/9 artifacts without modifying them."""
import argparse
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.calibration import planned_client_schedules
from src.research_methods import noise_plan, client_estimates


def analyze(summary):
    if summary.get("dp_enabled") is not True or summary.get("secure_rng") is not False:
        raise ValueError("Expected public-data deterministic DP research summary")
    sizes = summary["partition_diagnostics"]["client_sizes"]
    schedules = planned_client_schedules(dict(enumerate(sizes)), summary["batch_size"],
                                        summary["number_of_communication_rounds"], summary["local_epochs"])
    target = summary.get("target_epsilon")
    if target is None or not math.isfinite(target) or target<=0:
        raise ValueError("Target epsilon required")
    shared = noise_plan(schedules,target,"shared")
    individual = noise_plan(schedules,target,"client_calibrated")
    return dict(target_epsilon=target, sizes=sizes, partition=summary["partition_diagnostics"],
                shared_sigma=shared, individual_sigma=individual,
                shared_estimates=client_estimates(schedules,shared),
                individual_estimates=client_estimates(schedules,individual),
                status="counterfactual_accountant_estimates_not_training_results")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary",type=Path)
    args=parser.parse_args()
    print(json.dumps(analyze(json.loads(args.summary.read_text(encoding="utf-8"))),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
