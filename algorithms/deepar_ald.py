import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from sparsemax import Sparsemax
from .modules import *


class deepar_ald(nn.Module):
    def __init__(self, d_lag, d_cov, d_output, d_hidden, dropout, N, seq_len, moving_avg, beta, alpha, num_domains):
        super().__init__()
        self.seq_len = seq_len
        self.moving_avg = moving_avg
        d_input = d_lag + d_cov 
        self.d_hidden = d_hidden
        d_latent = d_hidden
        self.beta = beta
        self.alpha = alpha
        self.num_domains = num_domains # training domains

        # self.decompsition = series_decomp(self.moving_avg)
        self.decompsition = series_decomp_adaptive(d_lag)

        self.vae_encoder_seasonal = vae_encoder(1, d_hidden, d_latent, dropout, seq_len)
        self.vae_encoder_trend = vae_encoder(1, d_hidden, d_latent, dropout, seq_len)
        self.z_in_layer = nn.Linear(self.d_hidden + seq_len*d_input, seq_len*d_input)
        self.vae_decoder_seasonal = cvae_decoder(d_latent, d_hidden, 1, seq_len, num_domains)
        self.vae_decoder_trend = cvae_decoder(d_latent, d_hidden, 1, seq_len, num_domains)
        self.w_trend = nn.Parameter(torch.ones(1))

        self.decoder = deepar_decoder(d_input, d_output, d_hidden, dropout, N)
        self.mse = nn.MSELoss(reduction='sum')

        
    def pretrain_z(self, X_cov, X_lag, d_outputseqlen, y, domain=None):
        seq_len, batch_size, _ = X_lag.size()
        x = X_lag.permute(1,0,2).contiguous()
        
        means = X_lag.mean(0, keepdim=True).detach()
        X_lag = X_lag - means
        stdev = torch.sqrt(torch.var(X_lag, dim=0, keepdim=True, unbiased=False)+ 1e-5).detach() 
        X_lag /= stdev
        X_lag_batch_first = X_lag.permute(1,0,2).contiguous()

        seasonal_init, trend_init = self.decompsition(X_lag_batch_first)

        one_hot_matrix = F.one_hot(domain.long(), num_classes=self.num_domains)

        z_seasonal, logvar_seasonal, mu_seasonal = self.vae_encoder_seasonal(seasonal_init)
        q_x_seasonal = self.vae_decoder_seasonal(z_seasonal, one_hot_matrix)

        z_trend, logvar_trend, mu_trend = self.vae_encoder_trend(trend_init)
        q_x_trend = self.vae_decoder_trend(z_trend, one_hot_matrix)
 
        q_x = q_x_seasonal + q_x_trend
        rec_loss = self.mse(q_x, X_lag_batch_first.squeeze(-1)) / batch_size
        kl_loss_seasonal = -0.5 * torch.sum(1 + logvar_seasonal - mu_seasonal.pow(2) - logvar_seasonal.exp()) / batch_size
        kl_loss_trend = -0.5 * torch.sum(1 + logvar_trend - mu_trend.pow(2) - logvar_trend.exp()) / batch_size
        kl_loss = kl_loss_seasonal + kl_loss_trend 
        total_loss = rec_loss + self.beta * kl_loss
        return q_x, total_loss, total_loss
    
    def forward(self, X_cov, X_lag, d_outputseqlen, y, domain=None, adapt_part='',padding='repeat'):
        # x: (past_steps, batch_size, input_dim)
        # y: (future_steps, batch_size, input_dim)
        seq_len, batch_size, _ = X_lag.size()

        means = X_lag.mean(0, keepdim=True).detach()
        X_lag = X_lag - means
        stdev = torch.sqrt(torch.var(X_lag, dim=0, keepdim=True, unbiased=False)+ 1e-5).detach() 
        X_lag /= stdev
        X_lag_batch_first = X_lag.permute(1,0,2).contiguous()

        # print(f"stdev={stdev.shape} X_lag={X_lag.shape}")
        seasonal_init, trend_init = self.decompsition(X_lag_batch_first)
        # print(f"X_lag_batch_first={X_lag_batch_first.shape}, seasonal_init={seasonal_init.shape}, trend_init={trend_init.shape}, X_cov={X_cov.shape}")
        if padding == 'zero':
            seq_len = seq_len + d_outputseqlen
            device = X_lag_batch_first.device
            zero_padding = torch.zeros_like(X_lag_batch_first[:,:d_outputseqlen]).to(device)
            seasonal_init = torch.cat((zero_padding,seasonal_init),dim=1)
            trend_init = torch.cat((zero_padding,trend_init),dim=1)
            X_lag_batch_first = torch.cat((zero_padding,X_lag_batch_first),dim=1)
            X_lag = X_lag_batch_first.permute(1,0,2).contiguous()
            zero_padding = torch.zeros_like(X_cov[:d_outputseqlen]).to(device)
            X_cov = torch.cat((zero_padding,X_cov),dim=0)

        if adapt_part == '':
            z_seasonal, logvar_seasonal, mu_seasonal = self.vae_encoder_seasonal(seasonal_init)
            z_trend, logvar_trend, mu_trend = self.vae_encoder_trend(trend_init)
            w_trend = torch.sigmoid(self.w_trend)
            z = w_trend * z_trend + (1 - w_trend) * z_seasonal
            # print(f'X_lag={X_lag.shape}  X_cov[:seq_len]={X_cov[:seq_len].shape}')
            inputs = torch.cat((X_lag, X_cov[:seq_len]), dim=-1)
            inputs = inputs.permute(1,0,2).contiguous()  
            inputs_w_z = self.z_in_layer(torch.cat((inputs.view(batch_size,-1), z), dim=-1))
            inputs = inputs + inputs_w_z.reshape(batch_size, seq_len, -1)
            loc, scale = self.decoder(inputs.permute(1,0,2).contiguous(), d_outputseqlen)
        elif adapt_part == 'decoder+z':
            with torch.no_grad():
                z_seasonal, logvar_seasonal, mu_seasonal = self.vae_encoder_seasonal(seasonal_init)
                z_trend, logvar_trend, mu_trend = self.vae_encoder_trend(trend_init)
            w_trend = torch.sigmoid(self.w_trend)
            z = w_trend * z_trend + (1 - w_trend) * z_seasonal
            inputs = torch.cat((X_lag, X_cov[:seq_len]), dim=-1)
            inputs = inputs.permute(1,0,2).contiguous()     
            inputs_w_z = self.z_in_layer(torch.cat((inputs.view(batch_size,-1), z), dim=-1))
            inputs = inputs + inputs_w_z.reshape(batch_size, seq_len, -1)
            loc, scale = self.decoder(inputs.permute(1,0,2).contiguous(), d_outputseqlen)
        elif adapt_part == 'decoder':
            with torch.no_grad():
                z_seasonal, logvar_seasonal, mu_seasonal = self.vae_encoder_seasonal(seasonal_init)
                z_trend, logvar_trend, mu_trend = self.vae_encoder_trend(trend_init)
                w_trend = torch.sigmoid(self.w_trend)
                z = w_trend * z_trend + (1 - w_trend) * z_seasonal
                inputs = torch.cat((X_lag, X_cov[:seq_len]), dim=-1)
                inputs = inputs.permute(1,0,2).contiguous()     
                inputs_w_z = self.z_in_layer(torch.cat((inputs.view(batch_size,-1), z), dim=-1))
                inputs = inputs + inputs_w_z.reshape(batch_size, seq_len, -1)
            loc, scale = self.decoder(inputs.permute(1,0,2).contiguous(), d_outputseqlen)
        loc = loc * stdev 
        loc = loc + means 

        return loc, scale, None
    
 
