"""Local client training for private and non-private federated experiments."""
import os
import json
import numpy as np
import torch
import flwr as fl
from torch.utils.data import DataLoader
from scripts.train_baseline import train, test
from src.privacy import create_privacy_engine, read_rdp_steps
from src.optimizers import build_local_optimizer
from src.reproducibility import derive_seed


class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid, net, train_data, test_loader, device, use_dp=False, run_config=None):
        self.run_config = run_config or {}
        self.cid = cid
        self.net = net
        if isinstance(train_data, DataLoader):
            self.train_loader = train_data
            self.client_dataset = getattr(train_data, "dataset", None)
        else:
            self.client_dataset = train_data
            self.train_loader = None
        self.test_loader = test_loader
        self.device = device
        self.use_dp = use_dp
        self.setup_time = 0.0
        
    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.net.state_dict().items()]
        
    def set_parameters(self, parameters):
        params_dict = zip(self.net.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.net.load_state_dict(state_dict, strict=True)
        
    def fit(self, parameters, config):
        import time
        import random
        start_fit = time.time()
        
        # 1. Deterministic per-client, per-round seed derivation
        base_seed = int(config.get("seed", self.run_config.get("seed", 42)))
        server_round = int(config.get("server_round", 1))
        client_seed = derive_seed(base_seed, self.cid, server_round)
        
        random.seed(client_seed)
        np.random.seed(client_seed)
        torch.manual_seed(client_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(client_seed)
        gen = torch.Generator()
        gen.manual_seed(client_seed)
        
        self.set_parameters(parameters)
        local_epochs = self.run_config.get("local_epochs", 1)
        batch_size = self.run_config.get("batch_size", 32)
        
        if self.client_dataset is not None:
            train_loader = DataLoader(
                self.client_dataset,
                batch_size=batch_size,
                shuffle=True,
                generator=gen
            )
        else:
            train_loader = self.train_loader
        
        if self.use_dp:
            dp_setup_start = time.time()
            optimizer = build_local_optimizer(self.net, self.run_config, True)
            
            from opacus import PrivacyEngine
            import warnings
            
            warnings.filterwarnings("ignore", message="Full backward hook is firing when gradients are computed with respect to module outputs since no inputs require gradients.*")
            
            secure_mode = self.run_config.get("secure_rng", False)
            privacy_engine = create_privacy_engine(secure_mode, verbose=self.run_config.get("verbose", False))
            noise_kwargs = {} if secure_mode else {"noise_generator": gen}
            self.net, optimizer, train_loader = privacy_engine.make_private(
                module=self.net,
                optimizer=optimizer,
                data_loader=train_loader,
                noise_multiplier=self.run_config.get("noise_multiplier", 1.0),
                max_grad_norm=self.run_config.get("max_grad_norm", 1.0),
                **noise_kwargs,
            )
            dp_setup_time = time.time() - dp_setup_start
            
            actual_sample_rate = getattr(train_loader, "sample_rate", -1.0)
            expected_steps = len(train_loader) * local_epochs
            
            grad_sample_valid = False
            grad_shapes = {}
            actual_batch_size = None
            opt_class = type(optimizer).__name__
            
            out_dir = self.run_config.get("out_dir", "results/stage4")
            if not secure_mode and not os.path.exists(os.path.join(out_dir, "validation.json")):
                batch_x, batch_y = next(iter(train_loader))
                actual_batch_size = len(batch_x)
                optimizer.zero_grad()
                loss = torch.nn.CrossEntropyLoss()(self.net(batch_x.to(self.device)), batch_y.to(self.device))
                loss.backward()
                for name, param in self.net.named_parameters():
                    if param.requires_grad and hasattr(param, "grad_sample"):
                        grad_sample_valid = True
                        grad_shapes[name] = list(param.grad_sample.shape)
                optimizer.zero_grad()
            
            # Re-align generator to start cleanly for training epochs
            gen.manual_seed(client_seed)
            train_start = time.time()
            for epoch in range(1, local_epochs + 1):
                train(self.net, self.device, train_loader, optimizer, epoch, report_metrics=False)
            train_time = time.time() - train_start

            actual_steps = read_rdp_steps(
                privacy_engine.accountant, actual_sample_rate,
                self.run_config.get("noise_multiplier", 1.0),
            )
            if actual_steps != expected_steps:
                raise RuntimeError(
                    f"DP step mismatch: expected {expected_steps}, accountant recorded {actual_steps}."
                )
            epsilon = privacy_engine.accountant.get_epsilon(delta=1e-5)
            print(f"[Client {self.cid}] Opacus Accountant Epsilon: {epsilon:.4f}")
            
            if not secure_mode and not os.path.exists(os.path.join(out_dir, "validation.json")):
                os.makedirs(out_dir, exist_ok=True)
                val_data = {
                    "grad_sample_present": grad_sample_valid,
                    "grad_sample_shapes": grad_shapes,
                    "clipping_C": self.run_config.get("max_grad_norm", 1.0),
                    "noise_sigma": self.run_config.get("noise_multiplier", 1.0),
                    "actual_batch_size_probed": actual_batch_size,
                    "optimizer_class": opt_class
                }
                with open(os.path.join(out_dir, "validation.json"), "w") as f:
                    json.dump(val_data, f, indent=4)
                    
            metrics = {
                "client_id": str(self.cid),
                "sample_rate": float(actual_sample_rate),
                "dp_steps": actual_steps,
                "sigma": float(self.run_config.get("noise_multiplier", 1.0)),
                "C": float(self.run_config.get("max_grad_norm", 1.0)),
                "setup_time": self.setup_time,
                "dp_setup_time": dp_setup_time,
                "train_time": train_time,
                "fit_total_time": time.time() - start_fit
            }
            self.net = self.net._module
        else:
            optimizer = build_local_optimizer(self.net, self.run_config, False)
                
            train_start = time.time()
            total_loss = 0.0
            for epoch in range(1, local_epochs + 1):
                epoch_loss, _ = train(self.net, self.device, train_loader, optimizer, epoch)
                total_loss += epoch_loss
            train_time = time.time() - train_start
            
            avg_train_loss = total_loss / local_epochs if local_epochs > 0 else 0.0
            metrics = {
                "client_id": str(self.cid),
                "setup_time": self.setup_time,
                "train_time": train_time,
                "fit_total_time": time.time() - start_fit,
                "train_loss": avg_train_loss
            }
                
        dataset_len = len(self.client_dataset) if self.client_dataset is not None else len(self.train_loader.dataset)
        return self.get_parameters(config={}), dataset_len, metrics


        
    def evaluate(self, parameters, config):
        import time
        start_eval = time.time()
        self.set_parameters(parameters)
        te_loss, acc = test(self.net, self.device, self.test_loader)
        eval_time = time.time() - start_eval
        return float(te_loss), len(self.test_loader.dataset), {"accuracy": acc, "eval_time": eval_time}

