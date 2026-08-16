import json
import os
from collections import OrderedDict

import numpy as np
import torch


def torch_save(base_dir, filename, data):
    os.makedirs(base_dir, exist_ok=True)
    torch.save(data, os.path.join(base_dir, filename))


def torch_load(base_dir, filename):
    path = os.path.join(base_dir, filename)
    return torch.load(path, map_location=torch.device("cpu"), weights_only=False)


def save(base_dir, filename, data):
    os.makedirs(base_dir, exist_ok=True)
    with open(os.path.join(base_dir, filename), "w", encoding="utf-8") as handle:
        json.dump(data, handle)


def convert_to_networkx(data_loader):
    import networkx as nx

    graph = nx.Graph()
    for data in data_loader:
        graph.add_nodes_from(range(data.num_nodes))
        graph.add_edges_from(data.edge_index.t().tolist())
    return graph


def convert_tensor_to_np(state_dict):
    return OrderedDict(
        (key, value.clone().detach().cpu().numpy()) for key, value in state_dict.items()
    )


def convert_np_to_tensor(state_dict, gpu_id, skip_stat=False, model=None):
    output = OrderedDict()
    for key, value in state_dict.items():
        if skip_stat and ("running" in key or "tracked" in key):
            output[key] = model[key]
            continue
        tensor = torch.as_tensor(value).cuda(gpu_id)
        output[key] = tensor if tensor.ndim == 0 else tensor.requires_grad_()
    return output


def get_state_dict(model):
    return convert_tensor_to_np(model.state_dict())


def get_partial_state_dict(model, keywords):
    selected = OrderedDict(
        (key, value)
        for key, value in model.state_dict().items()
        if any(keyword in key for keyword in keywords)
    )
    return convert_tensor_to_np(selected)


def set_state_dict(model, state_dict, gpu_id):
    model.load_state_dict(convert_np_to_tensor(state_dict, gpu_id, model=model.state_dict()))


def set_partial_state_dict(model, state_dict, gpu_id):
    update = convert_np_to_tensor(state_dict, gpu_id, model=model.state_dict())
    current = model.state_dict()
    current.update(update)
    model.load_state_dict(current)
