import torch
import torch.nn as nn
from algorithms.layers.Embed import DataEmbedding_wo_pos_temp
from algorithms.layers.AutoCorrelation import AutoCorrelation, AutoCorrelationLayer
from algorithms.layers.Autoformer_EncDec import Encoder, Decoder, EncoderLayer, DecoderLayer, my_Layernorm, series_decomp
from .modules import *

class autoformer(nn.Module):
    """
    Autoformer is the first method to achieve the series-wise connection,
    with inherent O(LlogL) complexity
    """
    def __init__(self, d_lag, d_cov, d_output, d_hidden, dropout, N, seq_len, pred_len, moving_avg):
    # def __init__(self, configs):
        super(autoformer,self).__init__()
        self.seq_len = seq_len
        self.moving_avg = moving_avg
        # print('d_cov=',d_cov)
        d_input = d_lag + d_cov  
        self.d_hidden = d_hidden
        self.dropout = dropout

        self.label_len = pred_len
        self.pred_len = pred_len
        self.output_attention = False
        n_heads = 4
        factor = 1
        # Decomp
        kernel_size = self.moving_avg
        self.decomp = series_decomp(kernel_size)

        # Embedding
        self.enc_embedding = DataEmbedding_wo_pos_temp(d_input, self.d_hidden)
        self.dec_embedding = DataEmbedding_wo_pos_temp(d_input, self.d_hidden)

        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AutoCorrelationLayer(
                        AutoCorrelation(False, factor, attention_dropout=self.dropout,
                                        output_attention=self.output_attention),
                        self.d_hidden, n_heads),
                    self.d_hidden,
                    self.d_hidden,
                    moving_avg=self.moving_avg,
                    dropout=self.dropout,
                    activation='gelu'
                ) for l in range(N)
            ],
            norm_layer=my_Layernorm(self.d_hidden)
        )
        # Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AutoCorrelationLayer(
                        AutoCorrelation(True, factor, attention_dropout=self.dropout,
                                        output_attention=False),
                        self.d_hidden, n_heads),
                    AutoCorrelationLayer(
                        AutoCorrelation(False, factor, attention_dropout=self.dropout,
                                        output_attention=False),
                        self.d_hidden, n_heads),
                    self.d_hidden,
                    d_output,
                    self.d_hidden,
                    moving_avg=self.moving_avg,
                    dropout=self.dropout,
                    activation='gelu',
                )
                for l in range(N)
            ],
            norm_layer=my_Layernorm(self.d_hidden),
            projection=nn.Linear(self.d_hidden, d_output*2, bias=True)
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

        # X_cov = torch.sum(X_cov, dim=-1, keepdim=True)
        X_cov = X_cov.permute(1,0,2).contiguous()
        x_mark_enc = X_cov[:, :seq_len, ]
        x_mark_dec = X_cov[:, -d_outputseqlen*2:, ]
        # decomp init
        mean = torch.mean(x_enc, dim=1).unsqueeze(1).repeat(1, self.pred_len, 1)
        zeros = torch.zeros([x_dec.shape[0], self.pred_len, x_dec.shape[2]], device=x_enc.device)
        seasonal_init, trend_init = self.decomp(x_enc)
        # decoder input
        trend_init = torch.cat([trend_init[:, -self.label_len:, :], mean], dim=1)
        seasonal_init = torch.cat([seasonal_init[:, -self.label_len:, :], zeros], dim=1)
        # enc
        # v = x_enc+x_mark_enc
        # print(v.shape,'vvv')
        # v = torch.cat((x_enc, x_mark_enc),dim=-1)
        # print(v.shape,x_enc.shape,'===',x_mark_enc.shape)
        enc_out = self.enc_embedding(torch.cat((x_enc, x_mark_enc),dim=-1))
        enc_out, attns = self.encoder(enc_out)
        # dec
        # print(f"seasonal_init={seasonal_init.shape}, x_mark_dec={x_mark_dec.shape}")
        dec_out = self.dec_embedding(torch.cat((seasonal_init, x_mark_dec),dim=-1))
        seasonal_part, trend_part = self.decoder(dec_out, enc_out, trend=trend_init)
        # final
        dec_out = trend_part + seasonal_part
        loc = dec_out.permute(1,0,2).contiguous()
        loc = loc[-d_outputseqlen:]

        loc, scale = torch.split(loc, 1, dim=-1)

        loc = loc * stdev 
        loc = loc + means 

        scale = F.softplus(scale)+ self.epsilon 

        return loc, scale, None