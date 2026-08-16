import time

import numpy as np
import torch

import global_var as gvr
from misc.utils import get_partial_state_dict, get_state_dict, set_partial_state_dict, torch_save
from models.nets import LGCN
from modules.federated import ServerModule


class Server(ServerModule):
    def __init__(self, args, shared, gpu_id):
        super().__init__(args, shared, gpu_id)
        self.model = LGCN(
            torch.tensor(1.0), args.n_feat, args.n_dims, args.n_clss, args
        ).cuda(gpu_id)

    def on_round_begin(self, current_round):
        self.current_round = current_round
        self.sd["global"] = {
            "model": get_partial_state_dict(self.model, gvr.HYP_AGG_KEYWORDS)
        }

    def on_round_complete(self, updated):
        started = time.time()
        local_weights, local_sizes = [], []
        for client_id in updated:
            local_weights.append(self.sd[client_id]["model"].copy())
            local_sizes.append(self.sd[client_id]["train_size"])
            del self.sd[client_id]
        ratio = (np.asarray(local_sizes) / np.sum(local_sizes)).tolist()
        set_partial_state_dict(self.model, self.aggregate(local_weights, ratio), self.gpu_id)
        self.logger.print(f"global model updated ({time.time() - started:.2f}s)")
        torch_save(
            self.args.checkpt_path,
            "server_state.pt",
            {"model": get_state_dict(self.model)},
        )
