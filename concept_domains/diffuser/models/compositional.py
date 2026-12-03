import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .temporal import TemporalUnet


class TaskPredictor(nn.Module):
    """
    Auxiliary head that predicts task labels from latents.
    Forces the latent to encode task-relevant information.
    """
    def __init__(self, latent_dim: int, n_tasks: int = 4, hidden_dim: int = 64):
        super().__init__()
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_tasks),
        )
        # Task labels: 0=yellow, 1=red, 2=bowl, 3=cube
        self.task_to_idx = {'yellow': 0, 'red': 1, 'bowl': 2, 'cube': 3}

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: [batch, latent_dim] or [batch, n_primitives, latent_dim]
        Returns:
            logits: [batch, n_tasks]
        """
        if z.dim() == 3:
            z = z.mean(dim=1)  # Average over primitives
        return self.predictor(z)


class PrimitiveEncoder(nn.Module):
    """
    Minimal encoder that maps a clean trajectory x_start -> K latent primitives.

    Args:
        state_dim: per-timestep dimensionality of the encoded demonstration.
        horizon: number of timesteps expected (used for shape checks).
        n_primitives: number of primitives K.
        latent_dim: dimensionality of each primitive latent L.
        hidden_dim: hidden size for the MLP.
        pooling: 'mean' pools over time; 'flat' flattens the sequence; 'last' uses final timestep.
        stride: temporal stride for subsampling before encoding.
        encoder_layers: number of hidden layers in the MLP.
    """

    def __init__(
        self,
        state_dim: int,
        horizon: int,
        n_primitives: int = 2,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        pooling: str = "mean",
        stride: int = 1,
        encoder_layers: int = 2,
    ):
        super().__init__()
        assert pooling in ("mean", "flat", "last")
        self.state_dim = state_dim
        self.horizon = horizon
        self.n_primitives = n_primitives
        self.latent_dim = latent_dim
        self.pooling = pooling
        self.stride = max(1, int(stride))
        self.effective_horizon = None if horizon is None else int(math.ceil(horizon / self.stride))
        self.encoder_layers = max(1, int(encoder_layers))

        if pooling in ("mean", "last"):
            encoder_in_dim = state_dim
        else:  # flat
            if self.effective_horizon is None:
                raise ValueError("flat pooling requires a fixed horizon")
            encoder_in_dim = state_dim * self.effective_horizon

        layers = [nn.Linear(encoder_in_dim, hidden_dim), nn.GELU()]
        for _ in range(self.encoder_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
        self.encoder = nn.Sequential(*layers)
        self.to_latent = nn.Linear(hidden_dim, n_primitives * latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, horizon, state_dim] clean trajectory.
        Returns:
            z: [batch, n_primitives, latent_dim]
        """
        assert x.dim() == 3, f"Expected 3D input, got {x.dim()}D"
        b, h_in, d = x.shape
        if self.horizon is not None:
            assert h_in == self.horizon, f"horizon mismatch: expected {self.horizon}, got {h_in}"
        assert d == self.state_dim, f"state_dim mismatch: expected {self.state_dim}, got {d}"
        if self.stride > 1:
            x = x[:, ::self.stride, :]
        h = x.shape[1]
        if self.effective_horizon is not None:
            assert h == self.effective_horizon, f"stride horizon mismatch: expected {self.effective_horizon}, got {h}"

        if self.pooling == "mean":
            pooled = x.mean(dim=1)
        elif self.pooling == "last":
            pooled = x[:, -1, :]
        else:  # flat
            pooled = x.reshape(b, -1)

        h_enc = self.encoder(pooled)
        z = self.to_latent(h_enc).reshape(b, self.n_primitives, self.latent_dim)
        return z


class MultiPrimitiveEncoder(nn.Module):
    """
    Uses a separate encoder MLP for each primitive latent.
    """
    def __init__(
        self,
        state_dim: int,
        horizon: int,
        n_primitives: int = 2,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        pooling: str = "mean",
        stride: int = 1,
        encoder_layers: int = 2,
    ):
        super().__init__()
        assert pooling in ("mean", "flat", "last")
        self.state_dim = state_dim
        self.horizon = horizon
        self.n_primitives = n_primitives
        self.latent_dim = latent_dim
        self.pooling = pooling
        self.stride = max(1, int(stride))
        self.effective_horizon = None if horizon is None else int(math.ceil(horizon / self.stride))
        self.encoder_layers = max(1, int(encoder_layers))

        if pooling in ("mean", "last"):
            encoder_in_dim = state_dim
        else:  # flat
            if self.effective_horizon is None:
                raise ValueError("flat pooling requires a fixed horizon")
            encoder_in_dim = state_dim * self.effective_horizon

        def _make_encoder():
            layers = [nn.Linear(encoder_in_dim, hidden_dim), nn.GELU()]
            for _ in range(self.encoder_layers - 1):
                layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
            layers.append(nn.Linear(hidden_dim, latent_dim))
            return nn.Sequential(*layers)

        self.encoders = nn.ModuleList([_make_encoder() for _ in range(self.n_primitives)])

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        if self.pooling == "mean":
            return x.mean(dim=1)
        if self.pooling == "last":
            return x[:, -1, :]
        return x.reshape(x.shape[0], -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, horizon, state_dim] clean trajectory.
        Returns:
            z: [batch, n_primitives, latent_dim]
        """
        assert x.dim() == 3, f"Expected 3D input, got {x.dim()}D"
        b, h_in, d = x.shape
        if self.horizon is not None:
            assert h_in == self.horizon, f"horizon mismatch: expected {self.horizon}, got {h_in}"
        assert d == self.state_dim, f"state_dim mismatch: expected {self.state_dim}, got {d}"
        if self.stride > 1:
            x = x[:, ::self.stride, :]
        h = x.shape[1]
        if self.effective_horizon is not None:
            assert h == self.effective_horizon, f"stride horizon mismatch: expected {self.effective_horizon}, got {h}"

        pooled = self._pool(x)
        zs = [enc(pooled).unsqueeze(1) for enc in self.encoders]
        return torch.cat(zs, dim=1)


class CompositionalTemporalUnet(nn.Module):
    """
    Wraps TemporalUnet to produce epsilon by summing primitive-specific outputs.

    epsilon(x_t, t; z) = sum_k epsilon_k(x_t, t; z_k)
    where each epsilon_k is the base TemporalUnet conditioned on the k-th latent.
    """

    def __init__(self, base_unet: TemporalUnet, n_primitives: int):
        super().__init__()
        self.base_unet = base_unet
        self.n_primitives = n_primitives

    def forward(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        time: torch.Tensor,
        dummy_cond: torch.Tensor = None,
        cond_obs: torch.Tensor = None,
        cond_im: torch.Tensor = None,
        use_dropout: bool = True,
        force_dropout: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x: [batch, horizon, transition_dim] noisy trajectory.
            z: [batch, n_primitives, latent_dim] primitive latents.
            time: [batch] diffusion timesteps.
            dummy_cond: optional classifier-free dummy conditioning; defaults to zeros if None.
            cond_obs: initial state conditioning (required by TemporalUnet).
            cond_im: optional image conditioning (unused in these domains).
        Returns:
            epsilon_hat with the same shape as x. All provided primitive latents are summed, even if the count differs from the training-time n_primitives.
        """
        assert z.dim() == 3, f"Expected z with 3 dims [B,K,L], got {z.shape}"
        b, k, l = z.shape
        if dummy_cond is None:
            dummy_cond = torch.zeros(b, l, device=z.device, dtype=z.dtype)

        eps_sum = None
        for idx in range(k):
            eps_k = self.base_unet(
                x,
                z[:, idx, :],
                time,
                dummy_cond=dummy_cond,
                cond_obs=cond_obs,
                cond_im=cond_im,
                use_dropout=use_dropout,
                force_dropout=force_dropout,
            )
            eps_sum = eps_k if eps_sum is None else eps_sum + eps_k
        return eps_sum
