import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5ForConditionalGeneration

from .modules import cvae_decoder, series_decomp_adaptive, vae_encoder


class ChronosARDecoder(nn.Module):
    def __init__(
        self,
        seq_len,
        pred_len,
        model_path="models/chronos-t5-base",
        freeze_backbone=False,
        train_last_layers=0,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.low_limit = -15.0
        self.high_limit = 15.0
        self.n_tokens = 4096
        self.n_special_tokens = 2
        self.n_bins = self.n_tokens - self.n_special_tokens
        self.pad_token_id = 0
        self.eos_token_id = 1

        self.model = T5ForConditionalGeneration.from_pretrained(model_path, local_files_only=True)
        self.model.config.use_cache = False
        if freeze_backbone:
            for param in self.model.parameters():
                param.requires_grad = False
        if train_last_layers > 0:
            for param in self.model.parameters():
                param.requires_grad = False
            for block in self.model.encoder.block[-train_last_layers:]:
                for param in block.parameters():
                    param.requires_grad = True
            for block in self.model.decoder.block[-train_last_layers:]:
                for param in block.parameters():
                    param.requires_grad = True
            for param in self.model.lm_head.parameters():
                param.requires_grad = True

        centers = torch.linspace(
            self.low_limit + (self.high_limit - self.low_limit) / (2 * self.n_bins),
            self.high_limit - (self.high_limit - self.low_limit) / (2 * self.n_bins),
            self.n_bins,
        )
        self.register_buffer("bin_centers", centers, persistent=False)

    def _tokenise(self, values):
        values = values.squeeze(-1).clamp(self.low_limit, self.high_limit)
        ratio = (values - self.low_limit) / (self.high_limit - self.low_limit)
        bin_ids = torch.floor(ratio * self.n_bins).long().clamp(0, self.n_bins - 1)
        return bin_ids + self.n_special_tokens

    def _append_eos(self, token_ids):
        eos = torch.full((token_ids.size(0), 1), self.eos_token_id, dtype=torch.long, device=token_ids.device)
        return torch.cat([token_ids, eos], dim=1)

    def _decode(self, token_ids):
        bin_ids = token_ids.long().clamp(self.n_special_tokens, self.n_tokens - 1) - self.n_special_tokens
        return self.bin_centers[bin_ids]

    def _teacher_forced_mean(self, logits, pred_len):
        token_ids = logits[:, :pred_len, :].argmax(dim=-1)
        values = self._decode(token_ids)
        return values.transpose(0, 1).unsqueeze(-1).contiguous()

    @torch.no_grad()
    def _generate_mean(self, input_ids, attention_mask, pred_len):
        generated = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            min_new_tokens=pred_len,
            max_new_tokens=pred_len,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            pad_token_id=self.pad_token_id,
            eos_token_id=self.eos_token_id,
        )
        token_ids = generated[:, -pred_len:]
        values = self._decode(token_ids)
        return values.transpose(0, 1).unsqueeze(-1).contiguous()

    def _model_inputs(self, input_ids, attention_mask, soft_prompt=None):
        if soft_prompt is None:
            return {"input_ids": input_ids, "attention_mask": attention_mask}

        embeddings = self.model.get_input_embeddings()(input_ids)
        embeddings = torch.cat([soft_prompt, embeddings], dim=1)
        prompt_mask = torch.ones(
            soft_prompt.size(0),
            soft_prompt.size(1),
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        attention_mask = torch.cat([prompt_mask, attention_mask], dim=1)
        return {"inputs_embeds": embeddings, "attention_mask": attention_mask}

    def forward(self, X_lag, d_outputseqlen, y=None, soft_prompt=None):
        context = X_lag[: self.seq_len].permute(1, 0, 2).contiguous()
        input_ids = self._append_eos(self._tokenise(context))
        attention_mask = torch.ones_like(input_ids)
        model_inputs = self._model_inputs(input_ids, attention_mask, soft_prompt=soft_prompt)

        token_loss = None
        if y is not None:
            target = y[:d_outputseqlen].permute(1, 0, 2).contiguous()
            labels = self._append_eos(self._tokenise(target))
            output = self.model(**model_inputs, labels=labels)
            token_loss = output.loss
            if self.training:
                loc = self._teacher_forced_mean(output.logits, d_outputseqlen)
            else:
                loc = self._generate_mean_from_inputs(model_inputs, d_outputseqlen)
        else:
            loc = self._generate_mean_from_inputs(model_inputs, d_outputseqlen)

        scale = torch.ones_like(loc).clamp_min(1e-4)
        return loc, scale, token_loss

    @torch.no_grad()
    def _generate_mean_from_inputs(self, model_inputs, pred_len):
        generated = self.model.generate(
            **model_inputs,
            min_new_tokens=pred_len,
            max_new_tokens=pred_len,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            pad_token_id=self.pad_token_id,
            eos_token_id=self.eos_token_id,
        )
        token_ids = generated[:, -pred_len:]
        values = self._decode(token_ids)
        return values.transpose(0, 1).unsqueeze(-1).contiguous()


class Chronos_ald(nn.Module):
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
        model_path="models/chronos-t5-base",
        freeze_backbone=False,
        train_last_layers=0,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.d_input = d_lag
        self.d_hidden = d_hidden
        self.pred_len = pred_len
        self.moving_avg = moving_avg
        self.beta = beta
        self.alpha = alpha
        self.num_domains = num_domains
        self.use_token_loss = True

        self.decompsition = series_decomp_adaptive(d_lag)
        self.vae_encoder_seasonal = vae_encoder(d_lag, d_hidden, d_hidden, dropout, seq_len)
        self.z_in_layer = nn.Linear(d_hidden + seq_len * d_lag, seq_len * d_lag)
        self.vae_decoder_seasonal = cvae_decoder(d_hidden, d_hidden, d_lag, seq_len, num_domains)
        self.vae_encoder_trend = vae_encoder(d_lag, d_hidden, d_hidden, dropout, seq_len)
        self.vae_decoder_trend = cvae_decoder(d_hidden, d_hidden, d_lag, seq_len, num_domains)
        self.w_trend = nn.Parameter(torch.ones(1))

        self.decoder = ChronosARDecoder(
            seq_len=seq_len,
            pred_len=pred_len,
            model_path=model_path,
            freeze_backbone=freeze_backbone,
            train_last_layers=train_last_layers,
        )
        self.mse = nn.MSELoss(reduction="sum")

    def _instance_norm(self, X_lag):
        means = X_lag.mean(0, keepdim=True).detach()
        centered = X_lag - means
        stdev = torch.sqrt(torch.var(centered, dim=0, keepdim=True, unbiased=False) + 1e-5).detach()
        return centered / stdev, means, stdev

    def _latent_inputs(self, X_lag, adapt_part="", return_z=False):
        seq_len, batch_size, _ = X_lag.size()
        X_lag_batch_first = X_lag.permute(1, 0, 2).contiguous()
        seasonal_init, trend_init = self.decompsition(X_lag_batch_first)

        if adapt_part == "":
            z_seasonal, _, _ = self.vae_encoder_seasonal(seasonal_init)
            z_trend, _, _ = self.vae_encoder_trend(trend_init)
            w_trend = torch.sigmoid(self.w_trend)
            z = w_trend * z_trend + (1 - w_trend) * z_seasonal
            inputs_w_z = self.z_in_layer(torch.cat((X_lag_batch_first.view(batch_size, -1), z), dim=-1))
            inputs = X_lag_batch_first + inputs_w_z.reshape(batch_size, seq_len, -1)
        elif adapt_part == "decoder+z":
            with torch.no_grad():
                z_seasonal, _, _ = self.vae_encoder_seasonal(seasonal_init)
                z_trend, _, _ = self.vae_encoder_trend(trend_init)
            w_trend = torch.sigmoid(self.w_trend)
            z = w_trend * z_trend + (1 - w_trend) * z_seasonal
            inputs_w_z = self.z_in_layer(torch.cat((X_lag_batch_first.view(batch_size, -1), z), dim=-1))
            inputs = X_lag_batch_first + inputs_w_z.reshape(batch_size, seq_len, -1)
        elif adapt_part == "decoder":
            with torch.no_grad():
                z_seasonal, _, _ = self.vae_encoder_seasonal(seasonal_init)
                z_trend, _, _ = self.vae_encoder_trend(trend_init)
                w_trend = torch.sigmoid(self.w_trend)
                z = w_trend * z_trend + (1 - w_trend) * z_seasonal
                inputs_w_z = self.z_in_layer(torch.cat((X_lag_batch_first.view(batch_size, -1), z), dim=-1))
                inputs = X_lag_batch_first + inputs_w_z.reshape(batch_size, seq_len, -1)
        else:
            raise ValueError(f"Unknown adapt_part: {adapt_part}")

        inputs = inputs.permute(1, 0, 2).contiguous()
        if return_z:
            return inputs, z
        return inputs

    def pretrain_z(self, X_cov, X_lag, d_outputseqlen, y, domain=None):
        X_lag, _, _ = self._instance_norm(X_lag)
        batch_size = X_lag.size(1)
        X_lag_batch_first = X_lag.permute(1, 0, 2).contiguous()
        seasonal_init, trend_init = self.decompsition(X_lag_batch_first)

        safe_domain = domain.long().clamp(min=0, max=self.num_domains - 1)
        one_hot_matrix = F.one_hot(safe_domain, num_classes=self.num_domains)

        z_seasonal, logvar_seasonal, mu_seasonal = self.vae_encoder_seasonal(seasonal_init)
        q_x_seasonal = self.vae_decoder_seasonal(z_seasonal, one_hot_matrix)

        z_trend, logvar_trend, mu_trend = self.vae_encoder_trend(trend_init)
        q_x_trend = self.vae_decoder_trend(z_trend, one_hot_matrix)

        q_x = q_x_seasonal + q_x_trend
        rec_loss = self.mse(q_x, X_lag_batch_first.squeeze(-1)) / batch_size
        kl_loss_seasonal = -0.5 * torch.sum(1 + logvar_seasonal - mu_seasonal.pow(2) - logvar_seasonal.exp()) / batch_size
        kl_loss_trend = -0.5 * torch.sum(1 + logvar_trend - mu_trend.pow(2) - logvar_trend.exp()) / batch_size
        total_loss = rec_loss + self.beta * (kl_loss_seasonal + kl_loss_trend)
        return q_x, total_loss, total_loss

    def forward(self, X_cov, X_lag, d_outputseqlen, y, domain=None, adapt_part="", padding="repeat"):
        X_lag, means, stdev = self._instance_norm(X_lag)
        y_norm = (y - means) / stdev
        inputs = self._latent_inputs(X_lag, adapt_part=adapt_part)
        loc, scale, token_loss = self.decoder(inputs, d_outputseqlen, y_norm)
        loc = loc * stdev + means
        scale = scale * stdev
        return loc, scale.clamp_min(1e-4), token_loss
