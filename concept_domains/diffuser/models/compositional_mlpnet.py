import torch
import torch.nn as nn

from .temporal import MLPnet


class CompositionalMLPnet(nn.Module):
    """
    Wraps MLPnet to accept primitive latents [B, K, L] by flattening to [B, K*L].
    Intended for horizon=1 compositional conditioning.
    """

    def __init__(
        self,
        transition_dim: int,
        n_primitives: int,
        latent_dim: int,
        returns_condition: bool = True,
        condition_dropout: float = 0.1,
        calc_energy: bool = False,
    ):
        super().__init__()
        self.n_primitives = n_primitives
        self.latent_dim = latent_dim
        self.cond_dim = n_primitives * latent_dim
        self.model = MLPnet(
            transition_dim=transition_dim,
            cond_dim=self.cond_dim,
            returns_condition=returns_condition,
            condition_dropout=condition_dropout,
            calc_energy=calc_energy,
        )

    def _flatten_cond(self, cond: torch.Tensor) -> torch.Tensor:
        if cond is None:
            return cond
        if cond.dim() == 3:
            return cond.reshape(cond.shape[0], -1)
        return cond

    def forward(self, x, cond, time, dummy_cond=None, cond_obs=None, cond_im=None, use_dropout=True, force_dropout=False):
        squeeze_horizon = False
        if x.dim() == 3 and x.shape[1] == 1:
            squeeze_horizon = True
            x_in = x[:, 0, :]
        else:
            x_in = x
        cond_flat = self._flatten_cond(cond)
        dummy_flat = self._flatten_cond(dummy_cond)
        if cond_flat is not None and (dummy_flat is None or dummy_flat.shape[-1] != cond_flat.shape[-1]):
            dummy_flat = torch.zeros(cond_flat.shape[0], cond_flat.shape[-1], device=cond_flat.device, dtype=cond_flat.dtype)
        out = self.model(
            x_in,
            cond_flat,
            time,
            dummy_cond=dummy_flat,
            cond_obs=cond_obs,
            cond_im=cond_im,
            use_dropout=use_dropout,
            force_dropout=force_dropout,
        )
        if squeeze_horizon:
            out = out.unsqueeze(1)
        return out
