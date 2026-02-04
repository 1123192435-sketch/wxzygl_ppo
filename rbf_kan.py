import torch
import torch.nn as nn
from typing import List


class RBFLinear(nn.Module):
    def __init__(self, in_features, out_features, grid_min=-1., grid_max=1., num_grids=2, spline_weight_init_scale=0.1):
        super().__init__()
        self.grid_min = grid_min
        self.grid_max = grid_max
        self.num_grids = num_grids
        self.grid = nn.Parameter(torch.linspace(grid_min, grid_max, num_grids), requires_grad=False)
        self.spline_weight = nn.Parameter(torch.randn(in_features * num_grids, out_features) * spline_weight_init_scale)

    def forward(self, x):
        x = x.unsqueeze(-1)
        basis1 = torch.exp(-((x - self.grid) / ((self.grid_max - self.grid_min) / (self.num_grids - 1))) ** 2)
        return basis1.view(basis1.size(0), -1).matmul(self.spline_weight)


class RBFKANLayer(nn.Module):

    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 grid_min: float = -1,
                 grid_max: float = 1,
                 num_grids: int = 2,
                 base_activation=nn.SiLU,
                 spline_weight_init_scale: float = 0.1,
                 use_base_update=True):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.use_base_update = use_base_update
        self.base_activation = base_activation()
        self.spline_weight_init_scale = spline_weight_init_scale
        self.rbf_linear = RBFLinear(input_dim, output_dim, grid_min, grid_max, num_grids, spline_weight_init_scale)
        self.base_linear = nn.Linear(input_dim, output_dim) if use_base_update else None

    def forward(self, x):
        # max_value = (torch.max(x)).item()
        # x = x / max_value
        ret = self.rbf_linear(x)
        if self.use_base_update:
            base = self.base_linear(self.base_activation(x))
            ret = ret + base
        return ret


class RBF_KAN(nn.Module):
    def __init__(
            self,
            layers_hidden: List[int],
            grid_min: float = -1,
            grid_max: float = 1,
            grid_size: int = 2,
            base_activation=nn.SiLU,
            use_base_update=False,
            spline_weight_init_scale: float = 0.1,

    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            RBFKANLayer(
                input_dim=in_dim,
                output_dim=out_dim,
                grid_min=grid_min,
                grid_max=grid_max,
                num_grids=grid_size,
                use_base_update=use_base_update,
                base_activation=base_activation,
                spline_weight_init_scale=spline_weight_init_scale
            ) for in_dim, out_dim in zip(layers_hidden[:-1], layers_hidden[1:])
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

class DnnNet(nn.Module):
    def __init__(self):
        super(DnnNet, self).__init__()
        self.fc1 = nn.Linear(126, 40)
        self.fc2 = nn.Linear(40, 40)
        self.fc3 = nn.Linear(70, 15)
        self.fc4 = nn.Linear(15, 2)
        num_fc = 40
        layers_hidden = [num_fc, num_fc]
        self.RBFKAN1 = RBF_KAN(layers_hidden=[42, num_fc])
        self.RBFKAN2 = RBF_KAN(layers_hidden=[num_fc, num_fc])
        self.RBFKAN3 = RBF_KAN(layers_hidden=[num_fc, 2])
        self.RBFKAN4 = RBF_KAN(layers_hidden=layers_hidden)
        self.RBFKAN5 = RBF_KAN(layers_hidden=layers_hidden)
        self.RBFKAN6 = RBF_KAN(layers_hidden=layers_hidden)
        self.RBFKAN7 = RBF_KAN(layers_hidden=layers_hidden)

    def forward(self, x):
        x1 = self.fc1(x)
        x1 = self.fc2(x1)

        x2 = self.RBFKAN2(x1)

        x3 = self.RBFKAN4(x2)
        x3 = x3 + x1

        x4 = self.RBFKAN5(x3)

        x5 = self.RBFKAN6(x4)
        x5 = x5 + x3

        x6 = self.RBFKAN7(x5)

        out = self.RBFKAN3(x6)
        return out
