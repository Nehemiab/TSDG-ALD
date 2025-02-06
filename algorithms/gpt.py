# https://github.com/DAMO-DI-ML/NeurIPS2023-One-Fits-All/blob/main/Zero-shot_Learning/models/GPT4TS.py

import numpy as np
import torch
import torch.nn as nn
from torch import optim

from transformers.models.gpt2.modeling_gpt2 import GPT2Model
from transformers import BertTokenizer, BertModel
from einops import rearrange
from transformers.models.gpt2.configuration_gpt2 import GPT2Config

class gpt(nn.Module):
    def __init__(self, d_lag, d_cov, d_output, d_hidden, dropout, N, seq_len, pred_len, patch_size, stride):
        super(gpt, self).__init__()
        self.patch_size = patch_size
        self.pretrain = True
        self.stride = stride
        self.patch_num = (seq_len - self.patch_size) // self.stride + 1
        self.gpt_layers = N
        # self.d_model = d_hidden
        self.d_model = 768
        self.pred_len = pred_len
        self.freeze = True

        self.padding_patch_layer = nn.ReplicationPad1d((0, self.stride)) 
        self.patch_num += 1
        # print(self.patch_num,'self.patch_num')
        if torch.cuda.is_available():
            device = 'cuda:0'
        else:
            device = 'cpu'
        if self.pretrain:
            self.gpt2 = GPT2Model.from_pretrained('gpt2', output_attentions=True, output_hidden_states=True)  # loads a pretrained GPT-2 base model
        else:
            print("------------------no pretrain------------------")
            self.gpt2 = GPT2Model(GPT2Config())
        self.gpt2.h = self.gpt2.h[:self.gpt_layers]
        # print("gpt2 = {}".format(self.gpt2))
        
        self.in_layer = nn.Linear(self.patch_size, self.d_model)
        # tmp_hidden = self.d_model * self.patch_num // 2
        self.out_layer = nn.Linear(self.d_model * self.patch_num, self.pred_len)
        # self.bn = nn.BatchNorm1d(tmp_hidden)
        # self.out_layer2 = nn.Linear(tmp_hidden, self.pred_len)

        if self.freeze and self.pretrain:
            for i, (name, param) in enumerate(self.gpt2.named_parameters()):
                if 'ln' in name or 'wpe' in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False

        for layer in (self.gpt2, self.in_layer, self.out_layer):
            layer.to(device=device)
            layer.train()
        
        self.cnt = 0
        self.mse = nn.MSELoss()


    # def forward(self, x, itr):
    
    def forward(self, X_cov, X_lag, d_outputseqlen, y, domain=None):
        # print(x.shape, 'x orig')

        x = X_lag.permute(1,0,2).contiguous()
        B, L, M = x.shape
        # print(x.shape, 'x')
        
        # simple instance norm
        means = x.mean(1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False)+ 1e-5).detach() 
        x /= stdev

        x = rearrange(x, 'b l m -> b m l')

        x = self.padding_patch_layer(x)
        # print(x.shape, 'after padding')
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)
        # print(x.shape, 'after unfold')

        # x = rearrange(x, 'b m n p -> (b m) n p')
        # print(x.shape, 'after rearrange')

        outputs = self.in_layer(x)
        # print('outputs >> in_layer',outputs.shape)
        outputs = self.gpt2(inputs_embeds=outputs.squeeze(1)).last_hidden_state
        # print('outputs is_gpt',outputs.shape)
        outputs = self.out_layer(outputs.reshape(B, -1))
        # outputs = self.bn(outputs)
        # outputs = self.out_layer2(outputs)

        # print('outputs >> out_layer',outputs.shape)
        # outputs = outputs[:, :d_outputseqlen]

        outputs = rearrange(outputs, '(b m) l -> b l m', b=B)

        outputs = outputs * stdev
        outputs = outputs + means
        y_hat = outputs.permute(1, 0, 2).contiguous()
        loss = self.mse(y_hat, y)
        return y_hat, loss, loss