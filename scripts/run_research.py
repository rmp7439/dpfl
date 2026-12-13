"""Separate sequential public CIFAR-10 research simulator.

Does not change Flower training or historical entrypoints. All diagnostics are
research-only; deterministic noise and data-derived metadata are not private.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path
from copy import deepcopy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from scripts.train_baseline import get_data, test
from src.config import FULL_CONFIG, SUBSET_CONFIG
from src.data import dirichlet_split
from src.controlled_partition import controlled_split
from src.model import SimpleCNN
from src.privacy import create_privacy_engine, read_rdp_steps
from src.calibration import planned_client_schedules
from src.research_methods import noise_plan, client_estimates, clipping_statistics, update_diagnostics
from src.experiment_identity import experiment_identity, partition_diagnostics
from src.reproducibility import derive_seed, get_model_hash
from src.artifacts import reserve_run_directory


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def arrays(model):
    return [p.detach().cpu().numpy().copy() for p in model.state_dict().values()]


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def train_client(model, dataset, cfg, sigma, seed, device, clipping, prox):
    seed_all(seed)
    local = deepcopy(model).to(device)
    # Evaluation leaves the global model in eval mode; Opacus validates before wrapping.
    local.train()
    reference = [p.detach().clone() for p in local.parameters()]
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True, generator=generator)
    optimizer = torch.optim.SGD(local.parameters(), lr=cfg["fed_lr"], momentum=0)
    engine = None
    if sigma is not None:
        engine = create_privacy_engine(False)
        local, optimizer, loader = engine.make_private(module=local, optimizer=optimizer,
            data_loader=loader, noise_multiplier=sigma, max_grad_norm=cfg["C"],
            noise_generator=torch.Generator(device=device).manual_seed(seed ^ 0x123456))
    local.train()
    totals = dict(examples=0, clipped=0, norm_sum=0., excess_norm_sum=0.)
    for _ in range(cfg["local_epochs"]):
        for x,y in loader:
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(local(x.to(device)), y.to(device), reduction="sum")
            loss = loss / max(len(y),1)
            # FedProx only for non-private reference: no unaccounted gradient
            # contribution to the Opacus per-example clipping mechanism.
            if prox:
                loss = loss + prox/2 * sum((p-r).square().sum() for p,r in zip(local.parameters(),reference))
            loss.backward()
            if clipping and engine is not None and len(y):
                for key,value in clipping_statistics(local,cfg["C"]).items():
                    totals[key] += value
            optimizer.step()
    if engine is not None:
        q = loader.sample_rate
        steps = read_rdp_steps(engine.accountant,q,sigma)
        if steps != len(loader)*cfg["local_epochs"]:
            raise RuntimeError("Unexpected local step count")
        local = local._module
    else:
        q,steps = None,None
    return arrays(local), dict(q=q, steps=steps, clipping=totals if clipping and engine else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-cifar-research",action="store_true",required=True)
    parser.add_argument("--method", choices=("fedavg","fedprox","shared","client_calibrated"),required=True)
    parser.add_argument("--partition-mode",choices=("dirichlet","balanced_dirichlet","quantity_skew"),default="dirichlet")
    parser.add_argument("--alpha",type=float,default=.1)
    parser.add_argument("--quantity-ratio",type=float,default=1.)
    parser.add_argument("--target-epsilon",type=float,default=4.)
    parser.add_argument("--C",type=float,default=1.)
    parser.add_argument("--prox",type=float,default=.01)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--rounds",type=int,default=2)
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--clipping-diagnostics",action="store_true")
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args()
    if args.rounds<1 or any(not math.isfinite(v) or v<=0 for v in (args.C,args.alpha,args.target_epsilon)) or not math.isfinite(args.prox) or args.prox<0:
        parser.error("Invalid numeric configuration")
    if not math.isfinite(args.quantity_ratio) or args.quantity_ratio<1 or (args.partition_mode!="quantity_skew" and args.quantity_ratio!=1):
        parser.error("Invalid quantity ratio")
    private=args.method in ("shared","client_calibrated")
    if args.clipping_diagnostics and not private:
        parser.error("Clipping diagnostics require a DP research method")
    out=Path(reserve_run_directory(args.output_dir))
    cfg=dict(FULL_CONFIG if args.full else SUBSET_CONFIG,C=args.C)
    seed_all(args.seed)
    torch.use_deterministic_algorithms(True)
    # CPU-only to reduce platform variability; independent of Flower runtime.
    device=torch.device("cpu")
    trainset,testset=get_data(None if args.full else cfg["num_samples"])
    if args.partition_mode=="dirichlet":
        partition,labels=dirichlet_split(trainset,cfg["num_clients"],args.alpha)
    else:
        partition,labels=controlled_split(trainset,cfg["num_clients"],mode=args.partition_mode,
            alpha=args.alpha,quantity_ratio=args.quantity_ratio,seed=args.seed)
    sizes={str(k):len(v) for k,v in partition.items()}
    schedules=planned_client_schedules(sizes,cfg["batch_size"],args.rounds,cfg["local_epochs"])
    noises=noise_plan(schedules,args.target_epsilon,args.method) if private else {}
    estimates=client_estimates(schedules,noises) if private else {}
    if private and max(estimates.values())>args.target_epsilon+1e-10:
        raise RuntimeError("Planned target exceeded")
    seed_all(args.seed)
    model=SimpleCNN().to(device)
    initial_hash=get_model_hash(arrays(model))
    records=[]
    for r in range(1,args.rounds+1):
        base=arrays(model)
        updates=[]; counts=[]; client_records=[]
        for cid,indices in sorted(partition.items()):
            update,record=train_client(model,Subset(trainset,indices),cfg,noises.get(str(cid)),
                derive_seed(args.seed,cid,r),device,args.clipping_diagnostics,
                args.prox if args.method=="fedprox" else 0.)
            if private:
                q,steps=schedules[str(cid)]
                if not math.isclose(record["q"],q,rel_tol=1e-9) or record["steps"]!=steps//args.rounds:
                    raise RuntimeError("Observed schedule differs from plan")
            updates.append(update);counts.append(len(indices))
            client_records.append(dict(client_id=cid,**record))
        weights=np.array(counts,dtype=np.float64)/sum(counts)
        aggregate=[sum(w*u[i].astype(np.float64) for w,u in zip(weights,updates)).astype(a.dtype)
                   for i,a in enumerate(base)]
        model.load_state_dict({k:torch.from_numpy(a) for k,a in zip(model.state_dict(),aggregate)})
        _,accuracy=test(model,device,DataLoader(testset,batch_size=cfg["batch_size"]))
        records.append(dict(round=r,accuracy=accuracy,clients=client_records,
                            drift=update_diagnostics(base,updates,counts)))
        np.savez(out/f"round_{r}.npz",*aggregate)
        write(out/"rounds_partial.json",records)
    write(out/"summary.json",dict(status="Success",method=args.method,seed=args.seed,
        partition_mode=args.partition_mode,alpha=args.alpha if args.partition_mode!="quantity_skew" else None,
        quantity_ratio=args.quantity_ratio,full=args.full,rounds=args.rounds,C=args.C,
        prox=args.prox if args.method=="fedprox" else 0.,batch_size=cfg["batch_size"],
        local_epochs=cfg["local_epochs"],learning_rate=cfg["fed_lr"],
        target_epsilon=args.target_epsilon if private else None,
        epsilon=max(estimates.values()) if private else None,client_epsilon=estimates,
        client_sigma=noises,initial_model_hash=initial_hash,final_model_hash=get_model_hash(arrays(model)),
        final_accuracy=records[-1]["accuracy"],history=records,
        **experiment_identity(trainset,testset,partition),
        partition_diagnostics=partition_diagnostics(partition,labels),
        privacy_status="public_data_diagnostic_only_not_private"))


if __name__=="__main__":
    main()
