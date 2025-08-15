import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from .modules import *
 

class DLinear_revin(nn.Module):
    def __init__(self, d_lag, d_cov, d_output, d_hidden, dropout, N, seq_len, pred_len, moving_avg):
        super().__init__()
        self.seq_len = seq_len
        self.d_input = d_input = d_lag
        # self.d_hidden = d_hidden
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.moving_avg = moving_avg
        self.decompsition = series_decomp(self.moving_avg)

        self.Linear_Seasonal = nn.Linear(self.seq_len * d_input, self.pred_len)
        self.Linear_Trend = nn.Linear(self.seq_len * d_input, self.pred_len)

        self.Linear_Seasonal.weight = nn.Parameter(
            (1 / self.seq_len) * torch.ones([self.pred_len, self.seq_len * d_input]))
        self.Linear_Trend.weight = nn.Parameter(
            (1 / self.seq_len) * torch.ones([self.pred_len, self.seq_len * d_input]))
        
        self.Linear_scale = nn.Linear(self.seq_len * d_input, self.pred_len)

        self.Linear_scale.weight = nn.Parameter(
            (1 / self.seq_len) * torch.ones([self.pred_len, self.seq_len * d_input]))
        
        self.mse = nn.MSELoss(reduction='mean')
        d_output = d_lag 
        self.epsilon = 1e-6
    
 
    def forward(self, X_cov, X_lag, d_outputseqlen, y=None, domain=None):
        seq_len, batch_size, _ = X_lag.size()
        X_lag = X_lag[:self.seq_len]


        means = X_lag.mean(0, keepdim=True).detach()
        X_lag = X_lag - means
        stdev = torch.sqrt(torch.var(X_lag, dim=0, keepdim=True, unbiased=False)+ 1e-5).detach() 
        X_lag /= stdev
        X_lag_batch_first = X_lag.permute(1,0,2).contiguous()

        seasonal_init, trend_init = self.decompsition(X_lag_batch_first)

        # include z into inputs
        seasonal_init = seasonal_init.view(batch_size,-1)
        seasonal_output = self.Linear_Seasonal(seasonal_init)
        trend_init = trend_init.view(batch_size,-1)
        trend_output = self.Linear_Trend(trend_init)
        loc = seasonal_output + trend_output

        loc = loc.t().unsqueeze(-1)
        
        output_scale = self.Linear_scale(X_lag_batch_first.view(batch_size,-1))
        scale = output_scale
        scale = F.softplus(scale.t().unsqueeze(-1))+ self.epsilon 

        loc = loc * stdev 
        loc = loc + means 

        return loc, scale, None

 
