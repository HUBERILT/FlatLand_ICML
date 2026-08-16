import numpy as np
import torch


def norm_normalization(data):
    span = np.max(data) - np.min(data)
    if span == 0:
        return np.zeros_like(data, dtype=float)
    return (data - np.min(data)) / span


def is_on_lorentz_manifold(x, k):
    spatial_norm = torch.sum(x[:, 1:] ** 2, dim=1)
    time_norm = x[:, 0] ** 2
    if not torch.all(torch.isclose(spatial_norm - time_norm, -k, atol=1e-1)):
        raise RuntimeError("embedding left the Lorentz manifold")
    return True
