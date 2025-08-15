import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .modules import *

 
class wavenet_revin(nn.Module):
    def __init__(self, d_lag, d_cov, d_output, d_hidden, dropout, N, kernel_size):
        super(wavenet_revin, self).__init__()
        self.upscale = nn.Linear(d_lag + d_cov, d_hidden)
        # Wavenet
        wnet_layers = nn.ModuleList([wavenet_cell(
                    d_hidden, d_hidden, 
                    kernel_size, padding=(kernel_size-1) * 2**i, 
                    dilation = 2**i) for i in range(N)])  
        self.wnet = nn.Sequential(*wnet_layers)
        # Output layer
        self.loc = nn.Linear(d_hidden, d_output)
        self.scale = nn.Linear(d_hidden, d_output)
        self.epsilon = 1e-6
        
    def forward(self, X_cov, X_lag, d_outputseqlen, y=None, domain=None):  
        dim_seq = X_lag.shape[0]

        X_lag = X_lag[:dim_seq]
        means = X_lag.mean(0, keepdim=True).detach()
        X_lag = X_lag - means
        stdev = torch.sqrt(torch.var(X_lag, dim=0, keepdim=True, unbiased=False)+ 1e-5).detach() 
        X_lag /= stdev

        h = torch.cat((X_lag, X_cov[:dim_seq]), dim=-1)

        h = self.upscale(h)
        # Apply wavenet
        _, h = self.wnet((h.permute(1, 2, 0), 0))
        # Output layers - location & scale of the distribution
        output = h[:, :, -d_outputseqlen:].permute(2, 0, 1)

        y_hat_loc = self.loc(output)
        y_hat_loc = y_hat_loc * stdev 
        y_hat_loc = y_hat_loc + means 

        y_hat_scale = F.softplus(self.scale(output)) + self.epsilon
        return y_hat_loc, y_hat_scale, None 
