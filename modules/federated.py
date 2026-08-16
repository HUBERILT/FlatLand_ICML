import os
import time
from collections import OrderedDict

import numpy as np
import torch

from data.loader import DataLoader
from misc.utils import save
from modules.logger import Logger


class ServerModule:
    def __init__(self, args, shared, gpu_id):
        self.args = args
        self.sd = shared
        self.gpu_id = gpu_id
        self.logger = Logger(args, gpu_id, is_server=True)

    @staticmethod
    def aggregate(local_weights, ratio=None):
        result = OrderedDict((key, None) for key in local_weights[0])
        if ratio is None:
            ratio = [1.0 / len(local_weights)] * len(local_weights)
        for key in result:
            result[key] = np.sum(
                [weights[key] * ratio[index] for index, weights in enumerate(local_weights)],
                axis=0,
            )
        return result


class ClientModule:
    def __init__(self, args, worker_id, gpu_id, shared):
        self.sd = shared
        self.gpu_id = gpu_id
        self.worker_id = worker_id
        self.args = args
        self.loader = DataLoader(args)
        self.logger = Logger(args, gpu_id)

    def switch_state(self, client_id):
        self.client_id = client_id
        self.loader.switch(client_id)
        self.logger.switch(client_id)
        if os.path.exists(os.path.join(self.args.checkpt_path, f"{client_id}_state.pt")):
            time.sleep(0.1)
            self.load_state()
        else:
            self.init_state()

    @torch.no_grad()
    def validate(self, mode="test"):
        predictions, targets, losses = [], [], []
        for batch in self.loader.pa_loader:
            batch = self.prepare_batch(batch).cuda(self.gpu_id)
            mask = batch.test_mask if mode == "test" else batch.val_mask
            output, loss = self.validation_step(batch, mask)
            predictions.append(output[mask])
            targets.append(batch.y[mask])
            losses.append(loss)
        predictions = torch.stack(predictions).view(-1, self.args.n_clss)
        targets = torch.stack(targets).view(-1)
        return self.accuracy(predictions, targets), float(np.mean(losses))

    @staticmethod
    def prepare_batch(batch):
        indices = batch.edge_index
        values = torch.ones(indices.shape[1], device=indices.device)
        size = (batch.x.shape[0], batch.x.shape[0])
        batch.edge_index = torch.sparse_coo_tensor(indices, values, size=size)
        zeros = torch.zeros((batch.x.shape[0], 1), dtype=batch.x.dtype, device=batch.x.device)
        batch.x = torch.cat([zeros, batch.x], dim=1)
        return batch

    @torch.no_grad()
    def validation_step(self, batch, mask):
        self.model.eval()
        output = self.model(batch, self.loader.k, self.gpu_id)
        if torch.sum(mask).item() == 0:
            return output, 0.0
        return output, self.model.compute_lss(output[mask], batch.y[mask]).item()

    @staticmethod
    def accuracy(predictions, targets):
        if targets.numel() == 0:
            return 1.0
        return predictions.argmax(dim=1).eq(targets).sum().item() / targets.size(0)

    def get_lr(self):
        return self.optimizer.param_groups[0]["lr"]

    def save_log(self):
        save(
            self.args.log_path,
            f"client_{self.client_id}.txt",
            {"args": vars(self.args), "log": self.log},
        )
