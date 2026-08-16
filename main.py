import json
import os
from datetime import datetime

import numpy as np

from data.loader import get_data
from misc.utils import convert_to_networkx
from misc.utils_hyp import norm_normalization
from models.flatland.client import Client
from models.flatland.server import Server
from modules.multiprocs import ParentProcess
from parser_1 import Parser


def load_initial_curvature(args):
    key = f"{args.dataset}:{args.n_clients}"
    if os.path.isfile(args.curvature_cache):
        with open(args.curvature_cache, encoding="utf-8") as handle:
            cached = json.load(handle).get("configurations", {}).get(key)
        if cached is not None:
            if len(cached) != args.n_clients:
                raise ValueError(f"invalid curvature cache entry for {key}")
            return [float(value) for value in cached]

    from GraphRicciCurvature.FormanRicci import FormanRicci

    averages = []
    for client_id in range(args.n_clients):
        graph = convert_to_networkx(get_data(args, client_id))
        curvature = FormanRicci(graph)
        curvature.compute_ricci_curvature()
        values = [curvature.G[u][v]["formanCurvature"] for u, v in graph.edges()]
        averages.append(sum(values) / len(values))
    normalized = norm_normalization(np.abs(np.asarray(averages))) + 0.7
    return normalized.tolist()


def configure(args):
    args.base_lr = args.lr
    args.weight_decay = 1e-6
    args.grad_k = True
    args.n_workers = min(args.n_workers, args.n_clients)
    args.data_path = os.path.abspath(args.data_root)
    args.base_path = os.path.abspath(args.output_root)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    trial = os.path.join(f"{args.dataset}_{args.mode}", f"clients_{args.n_clients}", f"{stamp}_{args.model}")
    args.checkpt_path = os.path.join(args.base_path, "checkpoints", trial)
    args.log_path = os.path.join(args.base_path, "logs", trial)
    args.csv_path = os.path.join(args.base_path, "csvs", f"{trial}.csv")
    summary_dir = os.path.join(args.base_path, "summary", args.fname, args.dataset, str(args.n_clients))
    args.summary_path = os.path.join(
        summary_dir,
        f"{args.dataset}_{args.n_clients}_{args.model}_e{args.n_eps}_lr{args.lr}_l2{args.loc_l2}_bc{args.bc}.csv",
    )
    for path in (os.path.dirname(args.csv_path), summary_dir):
        os.makedirs(path, exist_ok=True)

    args.norm_frc_list = load_initial_curvature(args)
    labels = set()
    sample = None
    for client_id in range(args.n_clients):
        sample = get_data(args, client_id)[0]
        labels.update(int(label) for label in sample.y.unique().tolist())
    args.n_feat = int(sample.x.shape[-1])
    args.n_clss = len(labels)
    return args


def main(args):
    args = configure(args)
    print(
        f"FlatLand | dataset={args.dataset} clients={args.n_clients} "
        f"rounds={args.n_rnds} final_ep={args.n_eps} seed={args.seed}"
    )
    ParentProcess(args, Server, Client).start()


if __name__ == "__main__":
    main(Parser().parse())
