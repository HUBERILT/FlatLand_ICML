import torch
import torch.nn as nn
import torch.nn.functional as F
from geoopt.manifolds.lorentz import Lorentz

from misc.utils_hyp import is_on_lorentz_manifold
from models.layer_hyp import LGCNConv, LorentzLinear


class LGCN(nn.Module):
    def __init__(self, k, n_feat, n_dims, n_clss, args):
        super().__init__()
        self.args = args
        self.k = nn.Parameter(
            k.clone().detach().log(),
            requires_grad=bool(args.learnable_k),
        )
        self.tran_lin = LorentzLinear(
            n_feat + 1, n_dims, bias=False, dropout=0, rescale=args.rescale
        )
        self.conv1 = LGCNConv(
            n_dims, n_dims, use_bias=True, dropout=0.1, rescale=args.rescale
        )
        self.conv2 = LGCNConv(
            n_dims, n_dims, use_bias=True, dropout=0.1, rescale=args.rescale
        )
        self.cls = nn.Linear(n_dims, n_clss)

    def forward(self, data, _initial_k=None, _gpu_id=None):
        x, edge_index = data.x, data.edge_index
        k = torch.sigmoid(self.k.exp() - 0.5) + self.args.bc
        self.manifold = Lorentz(k)
        x = self.manifold.expmap0(x)
        is_on_lorentz_manifold(x, self.manifold.k)
        x = self.tran_lin(x, k)
        x = self.conv1(x, edge_index, k)
        x = self.conv2(x, edge_index, k)
        x = self.manifold.logmap0(x)
        return self.cls(F.dropout(x, training=self.training))

    @staticmethod
    def compute_lss(output, label):
        return F.cross_entropy(output, label)
