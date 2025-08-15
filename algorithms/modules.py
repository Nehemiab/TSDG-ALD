import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
from lib.mmd import *


from transformers.models.gpt2.modeling_gpt2 import GPT2Model
from transformers import BertTokenizer, BertModel
from einops import rearrange
# from embed import DataEmbedding, DataEmbedding_wo_time
from transformers.models.gpt2.configuration_gpt2 import GPT2Config


class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """

    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x
    

class series_decomp(nn.Module):
    """
    Series decomposition block
    """

    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)
        self.register_buffer('dummy', torch.tensor(0))

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class DiscreteAdaptiveMovingAvg(nn.Module):
    def __init__(self, input_dim):
        super(DiscreteAdaptiveMovingAvg, self).__init__()
        
        self.potential_kernels = [5, 9, 13, 17]
        
        self.avg_blocks = nn.ModuleList([
            moving_avg(kernel_size=k, stride=1) for k in self.potential_kernels
        ])
        
        self.predictor = nn.Sequential(
            nn.Conv1d(input_dim, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(16, len(self.potential_kernels))
        )
        self.gumbel_tau = 1.0

    def forward(self, x):
        # x shape: [batch, seq_len, input_dim]
        x_permuted = x.permute(0, 2, 1)
        logits = self.predictor(x_permuted)
        if self.training:
            choices = F.gumbel_softmax(logits, tau=self.gumbel_tau, hard=False, dim=1)
            outputs = torch.stack([avg_block(x) for avg_block in self.avg_blocks], dim=1)
            choices = choices.unsqueeze(2).unsqueeze(3) #[batch, num_kernels, 1, 1]
            chosen_output = (outputs * choices).sum(dim=1)
        else:
            choice_indices = torch.argmax(logits, dim=1)
            chosen_output = torch.zeros_like(x)
            for i, idx in enumerate(choice_indices):
                chosen_output[i] = self.avg_blocks[idx](x[i].unsqueeze(0)).squeeze(0)
        return chosen_output
        
class series_decomp_adaptive(nn.Module):
    """
    Series decomposition block with an adaptive moving average.
    """
    def __init__(self, input_dim):
        super(series_decomp_adaptive, self).__init__()
        self.adaptive_moving_avg = DiscreteAdaptiveMovingAvg(input_dim=input_dim)
         
    def forward(self, x):
        # x is the raw input sequence: [batch_size, seq_len, input_dim]
        moving_mean = self.adaptive_moving_avg(x)
        res = x - moving_mean
        return res, moving_mean
    
 
def contains_nan(tensor):
    return torch.isnan(tensor).any().item()
  

class vae_encoder(nn.Module):
    def __init__(self, d_input, d_hidden, d_latent, dropout, seq_len):
        super().__init__()
        self.mlp = nn.Sequential(
                nn.Linear(seq_len * d_input, d_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),  # Add dropout for regularization
            )
        self.mu = nn.Linear(d_latent, d_latent)
        self.logvar= nn.Linear(d_latent, d_latent) 
 
    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, -1)
        x = self.mlp(x)
        mu = self.mu(x)
        logvar = self.logvar(x)
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return std * eps + mu, logvar, mu

class vae_rnn_encoder(nn.Module):
    def __init__(self, d_input, d_hidden, d_latent, dropout):
        super().__init__()
        # self.rnn = nn.
        self.rnn = nn.RNN(d_input, d_hidden, num_layers=1, dropout=dropout, batch_first=True, bidirectional=True)
        # self.rnn = nn.GRU(d_input, d_hidden, num_layers=1, dropout=dropout, batch_first=True, bidirectional=True)
        self.mu = nn.Linear(d_latent*2, d_latent)
        self.logvar= nn.Linear(d_latent*2, d_latent) 
 
    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        _, h_n = self.rnn(x)
        h_n = h_n.permute(1,0,2).contiguous() # --> [batch_size, 2, d_latent])  
        h_n = h_n.view(batch_size, -1)
        mu = self.mu(h_n)
        logvar = self.logvar(h_n)
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return std * eps + mu, logvar, mu

class vae_linear_decoder(nn.Module):
    def __init__(self, d_latent, d_input, seq_len):
        super().__init__()
        self.fc1 = nn.Linear(d_latent, d_input * seq_len)
 
    def forward(self, z_x):
        q_x = self.fc1(z_x)
        return q_x

class cvae_decoder(nn.Module):
    def __init__(self, d_latent, d_hidden, d_input, seq_len, d_dom):
        super().__init__()
        self.fc1 = nn.Linear(d_latent + d_dom, d_input * seq_len)
 
    def forward(self, z_x, d):
        inputs = torch.cat((z_x,d),dim=-1)
        q_x = self.fc1(inputs)
        return q_x


'''
forecasting model
'''

'''
deepar
'''
class deepar_decoder(nn.Module):
    def __init__(self, d_input, d_output, d_hidden, dropout, N):
        super(deepar_decoder, self).__init__()
        lstm = [nn.LSTM(d_input, d_hidden)]
        for i in range(N-1):
            lstm += [nn.LSTM(d_hidden, d_hidden)]    
        self.lstm = nn.ModuleList(lstm)
        self.drop = nn.ModuleList([nn.Dropout(dropout) for _ in range(N)])
        # Output distribution layers
        self.loc = nn.Linear(d_hidden * N, d_output)
        self.scale = nn.Linear(d_hidden * N, d_output)
        self.epsilon = 1e-6
        
    def forward(self, inputs, d_outputseqlen):
        h = []
        for i, layer in enumerate(self.lstm):
            outputs, _ = layer(inputs)
            outputs = self.drop[i](outputs)
            inputs = outputs
            h.append(outputs)
        h = torch.cat(h, -1)
        loc = self.loc(h[-d_outputseqlen:])
        scale = F.softplus(self.scale(h[-d_outputseqlen:]))
        return loc, scale + self.epsilon
 
class deepar_decoder_w_inter(nn.Module):
    def __init__(self, d_input, d_output, d_hidden, dropout, N):
        super(deepar_decoder_w_inter, self).__init__()
        lstm = [nn.LSTM(d_input, d_hidden)]
        for i in range(N-1):
            lstm += [nn.LSTM(d_hidden, d_hidden)]    
        self.lstm = nn.ModuleList(lstm)
        self.drop = nn.ModuleList([nn.Dropout(dropout) for _ in range(N)])
        # Output distribution layers
        self.loc = nn.Linear(d_hidden * N, d_output)
        self.scale = nn.Linear(d_hidden * N, d_output)
        self.epsilon = 1e-6
        
    def forward(self, inputs, d_outputseqlen):
        h = []
        for i, layer in enumerate(self.lstm):
            outputs, _ = layer(inputs)
            outputs = self.drop[i](outputs)
            inputs = outputs
            h.append(outputs)
        h = torch.cat(h, -1)
        intermediate_output = h[-d_outputseqlen:]
        loc = self.loc(h[-d_outputseqlen:])
        scale = self.scale(h[-d_outputseqlen:])
        scale = F.softplus(scale) + self.epsilon
        return loc, scale, intermediate_output
 
class DLinear_decoder(nn.Module):

    def __init__(self, d_lag, d_cov, d_output, d_hidden, dropout, N, seq_len, pred_len, moving_avg):
        super().__init__()
        self.seq_len = seq_len
        self.d_input = d_input = d_lag
        # self.d_hidden = d_hidden
        self.seq_len = seq_len
        self.pred_len = pred_len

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
    
 
    def forward(self, seasonal_init, trend_init, X_lag_batch_first):
        batch_size, seq_len, _ = X_lag_batch_first.size()

        # include z into inputs
        # seasonal_init = seasonal_init.view(batch_size,-1)
        seasonal_output = self.Linear_Seasonal(seasonal_init)
        # trend_init = trend_init.view(batch_size,-1)
        trend_output = self.Linear_Trend(trend_init)
        loc = seasonal_output + trend_output

        loc = loc.t().unsqueeze(-1)
        
        output_scale = self.Linear_scale(X_lag_batch_first.view(batch_size,-1))
        scale = output_scale
        scale = F.softplus(scale.t().unsqueeze(-1))+ self.epsilon 

        return loc, scale, None

'''
wavenet
'''

class CustomConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, dilation):
        super(CustomConv1d, self).__init__()
        k = np.sqrt(1 / (in_channels * kernel_size))
        weight_data = -k + 2 * k * torch.rand((out_channels, in_channels, kernel_size))
        bias_data = -k + 2 * k * torch.rand((out_channels))
        self.weight = nn.Parameter(weight_data, requires_grad=True)
        self.bias = nn.Parameter(bias_data, requires_grad=True)
        self.dilation = dilation
        self.padding = padding

    def forward(self, x):
        xp = F.pad(x, (self.padding, 0))
        return F.conv1d(xp, self.weight, self.bias, dilation=self.dilation)

class wavenet_cell(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, dilation):
        super(wavenet_cell, self).__init__()
        self.conv_dil = CustomConv1d(in_channels, out_channels * 2, kernel_size, padding, dilation)
        self.conv_skipres = nn.Conv1d(out_channels, out_channels * 2, 1)

    def forward(self, x):
        h_prev, skip_prev = x
        f, g = self.conv_dil(h_prev).chunk(2, 1)
        h_next, skip_next = self.conv_skipres(torch.tanh(f) * torch.sigmoid(g)).chunk(2, 1)
        
        return (h_prev + h_next, skip_prev + skip_next)

class wavenet_decoder(nn.Module):
    def __init__(self, d_input, d_output, d_hidden, N, kernel_size):
        super(wavenet_decoder, self).__init__()
        self.upscale = nn.Linear(d_input, d_hidden)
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
        
    def forward(self, inputs, d_outputseqlen, domain=None):  
        h = self.upscale(inputs)
        _, h = self.wnet((h.permute(1, 2, 0).contiguous(), 0))
        output = h[:, :, -d_outputseqlen:].permute(2, 0, 1)

        y_hat_loc = self.loc(output)
        y_hat_scale = F.softplus(self.scale(output)) + self.epsilon
        return y_hat_loc, y_hat_scale 
 
