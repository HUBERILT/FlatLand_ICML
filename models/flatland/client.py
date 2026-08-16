import os
import time

import pandas as pd
import torch

import global_var as gvr
from misc.utils import (
    convert_np_to_tensor,
    get_partial_state_dict,
    get_state_dict,
    set_state_dict,
    torch_load,
    torch_save,
)
from models.nets import LGCN
from modules.federated import ClientModule


class Client(ClientModule):
    def init_state(self):
        initial_k = torch.tensor(self.loader.init_k[self.client_id]).cuda(self.gpu_id)
        self.model = LGCN(
            initial_k,
            self.args.n_feat,
            self.args.n_dims,
            self.args.n_clss,
            self.args,
        ).cuda(self.gpu_id)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.args.base_lr,
            weight_decay=self.args.weight_decay,
        )
        self.log = {
            "train_lss": [],
            "ep_local_val_lss": [],
            "ep_local_val_acc": [],
            "rnd_local_val_lss": [],
            "rnd_local_val_acc": [],
            "ep_local_test_lss": [],
            "ep_local_test_acc": [],
            "rnd_local_test_lss": [],
            "rnd_local_test_acc": [],
        }

    def save_state(self):
        torch_save(
            self.args.checkpt_path,
            f"{self.client_id}_state.pt",
            {
                "optimizer": self.optimizer.state_dict(),
                "model": get_state_dict(self.model),
                "log": self.log,
            },
        )

    def load_state(self):
        loaded = torch_load(self.args.checkpt_path, f"{self.client_id}_state.pt")
        set_state_dict(self.model, loaded["model"], self.gpu_id)
        self.optimizer.load_state_dict(loaded["optimizer"])
        self.log = loaded["log"]

    def on_receive_message(self, current_round):
        self.current_round = current_round
        if self.loader.client_id != self.client_id:
            raise RuntimeError("client data and client state are inconsistent")
        update = self.sd["global"]["model"]
        self.prev_w = convert_np_to_tensor(update, self.gpu_id)
        self.set_flatland_state_dict(update)

    def set_flatland_state_dict(self, state_dict):
        received = convert_np_to_tensor(
            state_dict,
            self.gpu_id,
            skip_stat=True,
            model=self.model.state_dict(),
        )
        current = self.model.state_dict()
        for key, value in received.items():
            if "weight.weight" in key:
                current[key] = torch.cat((current[key][:, :1], value[:, 1:]), dim=1)
            else:
                current[key] = value
        self.model.load_state_dict(current)

    def on_round_begin(self):
        self.train()
        self.sd[self.client_id] = {
            "model": get_partial_state_dict(self.model, gvr.HYP_AGG_KEYWORDS),
            "train_size": len(self.loader.partition),
        }

    def local_l2_penalty(self):
        penalty = next(self.model.parameters()).new_zeros(())
        for name, parameter in self.model.named_parameters():
            if name not in self.prev_w:
                continue
            reference = self.prev_w[name].detach().to(
                device=parameter.device,
                dtype=parameter.dtype,
            )
            if "weight.weight" in name:
                parameter = parameter[:, 1:]
                reference = reference[:, 1:]
            penalty = penalty + (parameter - reference).pow(2).sum()
        return self.args.loc_l2 * penalty

    def result_row(self, epoch, val_loss, val_acc, test_loss, test_acc, samples):
        return {
            "model": self.args.model,
            "dataset": self.args.dataset,
            "mode": self.args.mode,
            "nclients": self.args.n_clients,
            "lr": self.args.base_lr,
            "seed": self.args.seed,
            "dims": self.args.n_dims,
            "nfeat": self.args.n_feat,
            "nclss": self.args.n_clss,
            "loc-l2": self.args.loc_l2,
            "nsamps": samples,
            "rnd": self.current_round + 1,
            "gpu": self.gpu_id,
            "cid": self.client_id,
            "ep": epoch,
            "c": float(self.model.manifold.k.detach().cpu()),
            "val_lss": float(val_loss),
            "test_lss": float(test_loss),
            "val_acc": val_acc,
            "test_acc": test_acc,
            "notes": (
                f"Init_k: {self.loader.init_k}; Learnable_k: {self.args.learnable_k}; "
                f"Optimizer: {self.args.optimizer}; Classifier: {self.args.classifier}; "
                f"Loss: {self.args.lss_func}; Rescale: {self.args.rescale}; "
                f"loc_l2: {self.args.loc_l2}"
            ),
        }

    def write_result(self, row):
        if not self.args.csv:
            return
        lock = self.sd["csv_lock"]
        with lock:
            exists = os.path.exists(self.args.csv_path)
            pd.DataFrame([row]).to_csv(
                self.args.csv_path,
                mode="a" if exists else "w",
                header=not exists,
                index=False,
            )

    def train(self):
        started = time.time()
        val_acc, val_loss = self.validate(mode="valid")
        test_acc, test_loss = self.validate(mode="test")
        self.logger.print(
            f"rnd:{self.current_round + 1}, ep:0, val_acc:{val_acc:.4f}, "
            f"test_acc:{test_acc:.4f} ({time.time() - started:.2f}s)"
        )
        self.log["ep_local_val_acc"].append(val_acc)
        self.log["ep_local_val_lss"].append(val_loss)
        self.log["ep_local_test_acc"].append(test_acc)
        self.log["ep_local_test_lss"].append(test_loss)
        self.write_result(self.result_row(0, val_loss, val_acc, test_loss, test_acc, 0))

        samples = 0
        for epoch in range(1, self.args.n_eps + 1):
            started = time.time()
            self.model.train()
            for batch in self.loader.pa_loader:
                self.optimizer.zero_grad()
                batch = self.prepare_batch(batch).cuda(self.gpu_id)
                samples = len(batch.x)
                output = self.model(batch, self.loader.k, self.gpu_id)
                train_loss = self.model.compute_lss(
                    output[batch.train_mask], batch.y[batch.train_mask]
                )
                if self.current_round > 0 and self.args.loc_l2 > 0:
                    train_loss = train_loss + self.local_l2_penalty()
                train_loss.backward(retain_graph=True)
                self.optimizer.step()

            val_acc, val_loss = self.validate(mode="valid")
            test_acc, test_loss = self.validate(mode="test")
            self.logger.print(
                f"rnd:{self.current_round + 1}, ep:{epoch}, val_acc:{val_acc:.4f}, "
                f"test_acc:{test_acc:.4f}, lr:{self.get_lr()} "
                f"({time.time() - started:.2f}s)"
            )
            self.log["train_lss"].append(train_loss.item())
            self.log["ep_local_val_acc"].append(val_acc)
            self.log["ep_local_val_lss"].append(val_loss)
            self.log["ep_local_test_acc"].append(test_acc)
            self.log["ep_local_test_lss"].append(test_loss)

        self.log["rnd_local_val_acc"].append(val_acc)
        self.log["rnd_local_val_lss"].append(val_loss)
        self.log["rnd_local_test_acc"].append(test_acc)
        self.log["rnd_local_test_lss"].append(test_loss)
        self.save_log()
        self.write_result(
            self.result_row(
                self.args.n_eps, val_loss, val_acc, test_loss, test_acc, samples
            )
        )
