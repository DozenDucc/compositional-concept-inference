import torch
import torch.nn as nn


class DemoSetEncoder(nn.Module):
    """
    Permutation-invariant encoder over a set of demonstrations.

    Given a set X = {x_j}_{j=1..M}, x_j ∈ R^{obs_dim}, it computes
        h_j = f(x_j)
        h   = mean_j h_j              (set pooling, permutation-invariant)
        z   = g(h) reshaped to [K, d]
    so that z = Enc_φ(X) is invariant to demo ordering.
    """

    def __init__(
        self,
        obs_dim: int = 21,
        hidden_dim: int = 128,
        latent_dim: int = 32,
        n_primitives: int = 2,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.n_primitives = n_primitives

        self.demo_mlp = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_primitives * latent_dim),
        )

    def forward(
        self,
        demos: torch.Tensor,
        autoencode: bool = False,
        average_latents: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            demos: [B, M, obs_dim] normalized demos
            autoencode: if True, bypass set pooling and encode a single demo.
            average_latents: if True, encode each demo to latents then average latents.
        Returns:
            z: [B, n_primitives, latent_dim]
        """
        assert demos.dim() == 3, f"Expected [B, M, D], got {demos.shape}"
        B, M, D = demos.shape
        assert D == self.obs_dim, f"Expected obs_dim={self.obs_dim}, got {D}"

        # h_j = f(x_j)
        h = self.demo_mlp(demos)  # [B, M, H]

        if autoencode:
            # Use a single demo (slot 0) to encode.
            pooled = h[:, 0, :]  # [B, H]
            z_flat = self.head(pooled)  # [B, K*d]
            return z_flat.view(B, self.n_primitives, self.latent_dim)

        if average_latents:
            # Encode each demo separately, then average latents.
            h_flat = h.reshape(B * M, -1)
            z_flat = self.head(h_flat)  # [B*M, K*d]
            z_per_demo = z_flat.view(B, M, self.n_primitives, self.latent_dim)
            z = z_per_demo.mean(dim=1)
            return z

        # Default: mean pool embeddings, then head.
        pooled = h.mean(dim=1)  # [B, H]
        z_flat = self.head(pooled)  # [B, K*d]
        return z_flat.view(B, self.n_primitives, self.latent_dim)
