import torch
import torch.nn as nn
import torch.nn.functional as F
from .FAN import FAN

class deepar_FAN(nn.Module):
    def __init__(self, d_lag, d_cov, d_output, d_hidden, dropout, N, seq_len, pred_len):
        super(deepar_FAN, self).__init__()
        lstm = [nn.LSTM(d_lag + d_cov, d_hidden)]
        for i in range(N - 1):
            lstm += [nn.LSTM(d_hidden, d_hidden)]    
        self.lstm = nn.ModuleList(lstm)
        self.drop = nn.ModuleList([nn.Dropout(dropout) for _ in range(N)])
        self.loc = nn.Linear(d_hidden * N, d_output)
        self.scale = nn.Linear(d_hidden * N, d_output)
        self.epsilon = 1e-6
        self.nm = FAN(seq_len, pred_len, 1, freq_topk = 20, rfft=True)

    def forward(self, X_cov, X_lag, d_outputseqlen, y=None, domain=None):
        dim_seq = X_lag.shape[0]

        X_lag_batch_first = X_lag.permute(1,0,2).contiguous() # B, T, N
        X_lag_batch_first = self.nm.normalize(X_lag_batch_first)
        X_lag = X_lag_batch_first.permute(1,0,2).contiguous()
        inputs = torch.cat((X_lag, X_cov[:dim_seq]), dim=-1)
        h = []
        for i, layer in enumerate(self.lstm):
            outputs, _ = layer(inputs)
            outputs = self.drop[i](outputs)
            inputs = outputs
            h.append(outputs)
        h = torch.cat(h, -1)
        # Output layers - location and scale of distribution
        loc = self.loc(h[-d_outputseqlen:])

        loc = loc.permute(1,0,2).contiguous()
        loc = self.nm.denormalize(loc)
        loc = loc.permute(1,0,2).contiguous()

        scale = F.softplus(self.scale(h[-d_outputseqlen:])) + self.epsilon
        return loc, scale, None
