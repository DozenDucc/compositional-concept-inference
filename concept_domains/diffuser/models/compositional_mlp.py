import torch
import torch.nn as nn

from .helpers import SinusoidalPosEmb


class CompositionalMLP(nn.Module):
    """
    Compositional denoiser for shapes with FiLM per primitive.

    Given noisy state x_t and timestep t, we compute a shared backbone feature h
    and modulate it for each primitive latent z_k:
        t_emb = SinusoidalPosEmb(t)
        h = backbone([x_t, t_emb])
        (gamma_k, beta_k) = A(z_k)
        h_k = (1 + gamma_k) ⊙ h + beta_k
        eps_k = head(h_k)
        eps = Σ_k eps_k
    """

    def __init__(
        self,
        obs_dim: int = 21,
        time_dim: int = 128,
        hidden_dim: int = 1024,
        latent_dim: int = 32,
        n_primitives: int = 2,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.time_dim = time_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.n_primitives = n_primitives

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.Mish(),
            nn.Linear(time_dim * 4, time_dim),
        )

        self.backbone = nn.Sequential(
            nn.Linear(obs_dim + time_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
        )

        self.affine = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim * 2),
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, obs_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        time: torch.Tensor,
        dummy_cond: torch.Tensor = None,
        cond_obs: torch.Tensor = None,
        cond_im: torch.Tensor = None,
        use_dropout: bool = True,
        force_dropout: bool = False,
        return_per_primitive: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, obs_dim] noisy input x_t
            cond: [B, K, latent_dim] primitive latents
            time: [B] integer timesteps
        Returns:
            eps_hat: [B, obs_dim] (and optionally per-primitive list)
        """
        assert x.dim() == 2, f"Expected x shape [B, {self.obs_dim}], got {x.shape}"
        assert cond.dim() == 3, f"Expected cond shape [B, K, d], got {cond.shape}"

        B, K, d = cond.shape
        assert d == self.latent_dim, f"cond latent_dim mismatch: expected {self.latent_dim}, got {d}"

        t_emb = self.time_mlp(time)
        base_inp = torch.cat([t_emb, x], dim=-1)
        h = self.backbone(base_inp)  # [B, H]

        eps_parts = []
        for k in range(K):
            gamma_beta = self.affine(cond[:, k, :])
            gamma, beta = torch.chunk(gamma_beta, 2, dim=-1)
            h_k = (1 + gamma) * h + beta
            eps_k = self.head(h_k)
            eps_parts.append(eps_k)

        eps_sum = torch.stack(eps_parts, dim=0).sum(dim=0)
        if return_per_primitive:
            return eps_sum, eps_parts
        return eps_sum
