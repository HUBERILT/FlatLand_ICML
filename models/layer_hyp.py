import math

import torch
import torch.nn as nn
from torch.nn.modules.module import Module


class LGCNConv(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        dropout=0.0,
        use_att=0,
        local_agg=0,
        use_bias=1,
        nonlin=None,
        rescale=False,
    ):
        super().__init__()
        self.linear = LorentzLinear(
            in_features, out_features, rescale, use_bias, dropout, nonlin=nonlin
        )
        self.agg = LorentzAgg(out_features, dropout, use_att, local_agg, rescale)

    def forward(self, x, adj, k):
        return self.agg(self.linear(x, k), adj, k)


class LorentzLinear(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        rescale=True,
        bias=True,
        dropout=0.1,
        scale=10,
        fixscale=False,
        nonlin=None,
    ):
        super().__init__()
        self.nonlin = nonlin
        self.in_features = in_features
        self.out_features = out_features
        self.rescale = rescale
        self.bias = bias
        self.weight = nn.Linear(in_features, out_features, bias=bias)
        self.reset_parameters()
        self.dropout = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.ones(()) * math.log(scale), requires_grad=not fixscale)

    def forward(self, x, k):
        if self.nonlin is not None:
            x = self.nonlin(x)
        x = self.weight(self.dropout(x))
        spatial = x.narrow(-1, 1, x.shape[-1] - 1)
        time = x.narrow(-1, 0, 1).sigmoid() * self.scale.exp() + 1.1
        scale = (time * time - 1) / (spatial * spatial).sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-8)
        spatial = spatial * scale.sqrt()
        if self.rescale:
            return torch.cat([time, spatial], dim=-1) * k.sqrt()
        time = ((spatial * spatial).sum(dim=-1, keepdim=True).clamp_min(1e-8) + k).sqrt()
        return torch.cat([time, spatial], dim=-1)

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.out_features)
        nn.init.uniform_(self.weight.weight, -stdv, stdv)
        with torch.no_grad():
            self.weight.weight[:, :: self.in_features] = 0
        if self.bias:
            nn.init.constant_(self.weight.bias, 0)


class LorentzAgg(Module):
    def __init__(self, in_features, dropout, use_att, local_agg, rescale=True):
        super().__init__()
        if use_att:
            raise ValueError("the released FlatLand configuration does not use attention")
        self.in_features = in_features
        self.dropout = dropout
        self.local_agg = local_agg
        self.rescale = rescale

    @staticmethod
    def inner(u, v, keepdim=True, dim=-1):
        d = u.size(dim) - 1
        uv = u * v
        if not keepdim:
            return -uv.narrow(dim, 0, 1).sum(dim=dim) + uv.narrow(dim, 1, d).sum(dim=dim)
        return torch.cat((-uv.narrow(dim, 0, 1), uv.narrow(dim, 1, d)), dim=dim).sum(
            dim=dim, keepdim=True
        )

    @staticmethod
    def project(x, k, dim=-1):
        spatial = x.narrow(dim, 1, x.size(dim) - 1)
        time = torch.sqrt(k + (spatial * spatial).sum(dim=dim, keepdim=True))
        return torch.cat((time, spatial), dim=dim)

    def forward(self, x, adj, k):
        support = torch.spmm(adj, x)
        denom = (-self.inner(support, support)).abs().clamp_min(1e-8).sqrt()
        output = support / denom
        return output * k.sqrt() if self.rescale else self.project(output, k)
