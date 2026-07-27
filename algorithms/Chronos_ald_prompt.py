import torch
import torch.nn as nn

from .Chronos_ald import Chronos_ald


class Chronos_ald_prompt(Chronos_ald):
    def __init__(
        self,
        d_lag,
        d_cov,
        d_output,
        d_hidden,
        dropout,
        N,
        seq_len,
        pred_len,
        moving_avg,
        beta,
        alpha,
        num_domains,
    ):
        super().__init__(
            d_lag,
            d_cov,
            d_output,
            d_hidden,
            dropout,
            N,
            seq_len,
            pred_len,
            moving_avg,
            beta,
            alpha,
            num_domains,
            freeze_backbone=True,
        )
        self.prompt_len = 4
        d_model = self.decoder.model.config.d_model
        self.prompt_generator = nn.Sequential(
            nn.LayerNorm(d_hidden),
            nn.Linear(d_hidden, self.prompt_len * d_model),
        )

    def _soft_prompt(self, z):
        prompt = self.prompt_generator(z)
        return prompt.view(z.size(0), self.prompt_len, self.decoder.model.config.d_model)

    def forward(self, X_cov, X_lag, d_outputseqlen, y, domain=None, adapt_part="", padding="repeat"):
        X_lag, means, stdev = self._instance_norm(X_lag)
        y_norm = (y - means) / stdev
        inputs, z = self._latent_inputs(X_lag, adapt_part=adapt_part, return_z=True)
        loc, scale, token_loss = self.decoder(
            inputs,
            d_outputseqlen,
            y_norm,
            soft_prompt=self._soft_prompt(z),
        )
        loc = loc * stdev + means
        scale = scale * stdev
        return loc, scale.clamp_min(1e-4), token_loss
