from .Chronos_ald import Chronos_ald


class Chronos_ald_frozen(Chronos_ald):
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
