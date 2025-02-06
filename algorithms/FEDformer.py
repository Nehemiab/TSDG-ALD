import torch
import torch.nn as nn
import torch.nn.functional as F
from algorithms.layers.Embed import DataEmbedding, DataEmbedding_wo_pos, DataEmbedding_wo_pos_temp
from algorithms.layers.AutoCorrelation import AutoCorrelation, AutoCorrelationLayer
from algorithms.layers.FourierCorrelation import FourierBlock, FourierCrossAttention
from algorithms.layers.MultiWaveletCorrelation import MultiWaveletCross, MultiWaveletTransform
from algorithms.layers.Autoformer_EncDec import Encoder, Decoder, EncoderLayer, DecoderLayer, my_Layernorm, series_decomp

# from layers.Autoformer_EncDec import Encoder, Decoder, EncoderLayer, DecoderLayer, my_Layernorm, series_decomp, series_decomp_multi
import math
import numpy as np
# https://github.com/MAZiqing/FEDformer/blob/master/models/FEDformer.py

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class FEDformer(nn.Module):
    def __init__(self, d_lag, d_cov, d_output, d_hidden, dropout, N, seq_len, pred_len, moving_avg):
    # def __init__(self, configs):
        super(FEDformer, self).__init__()
        # self.version = 'Wavelets'
        self.version = 'Wavelets'
        self.mode_select = 'random'
        self.modes = 64
        self.L = 3
        # N = 1
        self.base = 'legendre'
        d_input = d_lag + d_cov  
        self.d_hidden = d_hidden
        self.dropout = dropout
        self.seq_len = seq_len
        self.label_len = pred_len
        self.pred_len = pred_len
        d_model = d_hidden
        n_heads = 4
        # Decomp
        self.moving_avg = moving_avg
        kernel_size = moving_avg
        self.decomp = series_decomp(kernel_size)
 
        # Embedding
        self.enc_embedding = DataEmbedding_wo_pos_temp(d_input, self.d_hidden)
        self.dec_embedding = DataEmbedding_wo_pos_temp(d_input, self.d_hidden)


        if self.version == 'Wavelets':
            encoder_self_att = MultiWaveletTransform(ich=d_model, L=self.L, base=self.base)
            decoder_self_att = MultiWaveletTransform(ich=d_model, L=self.L, base=self.base)
            decoder_cross_att = MultiWaveletCross(in_channels=d_model,
                                                  out_channels=d_model,
                                                  seq_len_q=self.seq_len // 2 + self.pred_len,
                                                  seq_len_kv=self.seq_len,
                                                  modes=self.modes,
                                                  ich=d_model,
                                                  base=self.base,
                                                  activation='tanh')
        else:
            encoder_self_att = FourierBlock(in_channels=d_model,
                                            out_channels=d_model,
                                            seq_len=self.seq_len,
                                            modes=self.modes,
                                            mode_select_method=self.mode_select)
            decoder_self_att = FourierBlock(in_channels=d_model,
                                            out_channels=d_model,
                                            seq_len=self.seq_len//2+self.pred_len,
                                            modes=self.modes,
                                            mode_select_method=self.mode_select)
            decoder_cross_att = FourierCrossAttention(in_channels=d_model,
                                                      out_channels=d_model,
                                                      seq_len_q=self.seq_len//2+self.pred_len,
                                                      seq_len_kv=self.seq_len,
                                                      modes=self.modes,
                                                      mode_select_method=self.mode_select)
        # Encoder
        enc_modes = int(min(self.modes, self.seq_len//2))
        dec_modes = int(min(self.modes, (self.seq_len//2+self.pred_len)//2))
        print('enc_modes: {}, dec_modes: {}'.format(enc_modes, dec_modes))

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AutoCorrelationLayer(
                        encoder_self_att,
                        d_model, n_heads),

                    d_model,
                    d_hidden,
                    moving_avg=self.moving_avg,
                    dropout=self.dropout,
                    activation='gelu'
                ) for l in range(N)
            ],
            norm_layer=my_Layernorm(d_model)
        )
        # Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AutoCorrelationLayer(
                        decoder_self_att,
                        d_model, n_heads),
                    AutoCorrelationLayer(
                        decoder_cross_att,
                        d_model, n_heads),
                    d_model,
                    d_output,
                    d_hidden,
                    moving_avg=self.moving_avg,
                    dropout=self.dropout,
                    activation='gelu',
                )
                for l in range(N)
            ],
            norm_layer=my_Layernorm(d_model),
            projection=nn.Linear(d_model, d_output*2, bias=True)
        )
        self.epsilon = 1e-6


    def forward(self, X_cov, X_lag, d_outputseqlen, y, domain=None):
        means = X_lag.mean(0, keepdim=True).detach()
        X_lag = X_lag - means
        stdev = torch.sqrt(torch.var(X_lag, dim=0, keepdim=True, unbiased=False)+ 1e-5).detach() 
        X_lag /= stdev

        y = y - means
        y /= stdev

        y = torch.cat((X_lag[-d_outputseqlen:],y),dim=0)
        seq_len, batch_size, _ = X_lag.size()
        x_enc = X_lag.permute(1,0,2).contiguous()

        if self.training:
            x_dec = y.permute(1,0,2).contiguous()
        else:
            y = y.permute(1,0,2).contiguous()
            x_dec = torch.zeros_like(y[:, -d_outputseqlen:, :]).float()
            x_dec = torch.cat([y[:, :d_outputseqlen, :], x_dec], dim=1).float().to(x_enc.device)
        X_cov = X_cov.permute(1,0,2).contiguous()
        x_mark_enc = X_cov[:, :seq_len, ]
        x_mark_dec = X_cov[:, -d_outputseqlen*2:, ]

        # decomp init
        mean = torch.mean(x_enc, dim=1).unsqueeze(1).repeat(1, self.pred_len, 1)
        zeros = torch.zeros([x_dec.shape[0], self.pred_len, x_dec.shape[2]]).to(device)  # cuda()
        seasonal_init, trend_init = self.decomp(x_enc)

        trend_init = torch.cat([trend_init[:, -self.label_len:, :], mean], dim=1)
        seasonal_init = F.pad(seasonal_init[:, -self.label_len:, :], (0, 0, 0, self.pred_len))
        # enc
        enc_out = self.enc_embedding(torch.cat((x_enc, x_mark_enc),dim=-1))
        enc_out, attns = self.encoder(enc_out, None)

        # dec
        dec_out = self.dec_embedding(torch.cat((seasonal_init, x_mark_dec),dim=-1))
        seasonal_part, trend_part = self.decoder(dec_out, enc_out, x_mask=None, cross_mask=None,
                                                 trend=trend_init)
        
        # final
        dec_out = trend_part + seasonal_part
        loc = dec_out.permute(1,0,2).contiguous()
        loc = loc[-d_outputseqlen:]

        loc, scale = torch.split(loc, 1, dim=-1)

        loc = loc * stdev 
        loc = loc + means 

        scale = F.softplus(scale)+ self.epsilon 

        return loc, scale, None
        
  