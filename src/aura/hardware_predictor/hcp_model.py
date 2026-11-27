"""Multi-output MLP with dropout uncertainty for device performance."""
import torch
from torch import nn


class HCPModel(nn.Module):
    def __init__(self, input_dim, output_dim=4, hidden=(128, 64), dropout=0.15):
        super().__init__()
        layers=[]; last=input_dim
        for width in hidden:
            layers += [nn.Linear(last,width),nn.ReLU(),nn.Dropout(dropout)]; last=width
        layers += [nn.Linear(last,output_dim)]
        self.network=nn.Sequential(*layers)
    def forward(self,x): return self.network(x)
