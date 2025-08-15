import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .modules import *
from .FAN import FAN

 
class wavenet_FAN(nn.Module):
    def __init__(self, d_lag, d_cov, d_output, d_hidden, dropout, N, kernel_size, seq_len, pred_len):
        super(wavenet_FAN, self).__init__()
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
        self.nm = FAN(seq_len, pred_len, 1, freq_topk = 20, rfft=True)

    def forward(self, X_cov, X_lag, d_outputseqlen, y=None, domain=None):  
        dim_seq = X_lag.shape[0]

        X_lag_batch_first = X_lag.permute(1,0,2).contiguous() # B, T, N
        X_lag_batch_first = self.nm.normalize(X_lag_batch_first)
        X_lag = X_lag_batch_first.permute(1,0,2).contiguous()

        h = torch.cat((X_lag, X_cov[:dim_seq]), dim=-1)

        h = self.upscale(h)
        # Apply wavenet
        _, h = self.wnet((h.permute(1, 2, 0), 0))
        # Output layers - location & scale of the distribution
        output = h[:, :, -d_outputseqlen:].permute(2, 0, 1)

        loc = self.loc(output)

        loc = loc.permute(1,0,2).contiguous()
        loc = self.nm.denormalize(loc)
        loc = loc.permute(1,0,2).contiguous()

        y_hat_scale = F.softplus(self.scale(output)) + self.epsilon
        return loc, y_hat_scale, None 
