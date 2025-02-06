import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from lib.mmd import MMD_loss
from .wavenet import wavenet_cell

class wavenet_cedar(nn.Module):
    def __init__(self, d_lag, d_cov, d_output, d_hidden, dropout, N, kernel_size, gamma=1.0, loss_dis='abs', reg='dd'):
        super(wavenet_cedar, self).__init__()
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

        if torch.cuda.is_available():
            self.cuda()
        self.mmd_loss = MMD_loss('linear')
        self.gamma = gamma
        if loss_dis == 'abs':
            self.loss_dis = torch.abs
        else:
            self.loss_dis = torch.square
        self.reg = reg
 
    def forward(self, X_cov, X_lag, d_outputseqlen, y, domain=None):  
        dim_seq = X_lag.shape[0]
        h = torch.cat((X_lag, X_cov[:dim_seq]), dim=-1)

        h = self.upscale(h)
        # Apply wavenet
        _, h = self.wnet((h.permute(1, 2, 0), 0))
        # Output layers - location & scale of the distribution
        h_pred = h[:, :, -d_outputseqlen:].permute(2, 0, 1)
        y_hat_loc = self.loc(h_pred)
        y_hat_scale = F.softplus(self.scale(h_pred)) + self.epsilon

        y_hat_distr = Normal(y_hat_loc, y_hat_scale)
        # loss_y = -y_hat_distr.log_prob(y[-d_outputseqlen:]).mean()
        loss_y_tensor = -y_hat_distr.log_prob(y[-d_outputseqlen:]).mean(0) # (batch, 1)

        if self.training:
            uni_domains = torch.unique(domain)
            n_uni_domains = uni_domains.size(0)
            
            domains_rep_tensor = []
            domains_loss_tensor = []
            domains_loss_std_tensor = []
            for domain_i in uni_domains: # for each domain_i, get avg embedding
                indices = (domain == domain_i).nonzero(as_tuple=True)[0] # e.g. [0,1] torch.LongTensor
                domain_rep = h_pred[:,indices].mean(1) # (d_outputseqlen, hid)
                domains_rep_tensor.append(domain_rep)
                domains_loss_tensor.append(loss_y_tensor[indices].mean())
                if self.reg == 'ddd':
                    domains_loss_std_tensor.append(loss_y_tensor[indices].std(unbiased=False))

            domains_rep_tensor = torch.stack(domains_rep_tensor,dim=0) # (uni_dom, d_outputseqlen, N*hid)  
            domains_loss_tensor = torch.stack(domains_loss_tensor,dim=0) # (uni_dom)
            
            domain_mmd_matrix = self.mmd_loss(domains_rep_tensor.view(n_uni_domains,-1), domains_rep_tensor.view(n_uni_domains,-1), return_matrix=True)
            # Expand dimensions to facilitate broadcasting
            expanded_losses = domains_loss_tensor.unsqueeze(1)
            transposed_losses = expanded_losses.transpose(0, 1)
            # Compute the pairwise differences using broadcasting
            pairwise_loss_diff_matrix = self.loss_dis(expanded_losses - transposed_losses)
            
            if self.reg == 'ddd':
                domains_loss_std_tensor = torch.stack(domains_loss_std_tensor,dim=0) # (uni_dom)
                expanded_losses_std = domains_loss_std_tensor.unsqueeze(1)
                transposed_losses_std = expanded_losses_std.transpose(0, 1)
                sum_std = expanded_losses_std + transposed_losses_std
                sum_std_norm = 1/(sum_std+1)
            else:
                sum_std_norm = 1.
            penalty = torch.sum(domain_mmd_matrix * pairwise_loss_diff_matrix * sum_std_norm) / ((n_uni_domains-1) * (n_uni_domains))
            penalty = self.gamma * penalty
        else:
            penalty = 0.

        return y_hat_loc, y_hat_scale, penalty
