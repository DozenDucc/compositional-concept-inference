import torch
import torch.nn as nn

from models.unet1d import SinusoidalPosEmb


class PrimitiveEncoder(nn.Module):
    """Encodes a demonstration trajectory into K primitive latent vectors.

    Input:  (B, demo_horizon, obs_feat_dim)  -- encoded observation features
    Output: (B, K, L)                        -- K latent primitives
    """

    def __init__(self, input_dim, n_primitives, latent_dim,
                 demo_horizon, hidden_dim=512, latent_pooling='flat',
                 segment_demos=False, separate_encoders=False,
                 segment_length=None):
        super().__init__()
        if segment_demos and separate_encoders:
            raise ValueError(
                "Cannot use both segment_demos and separate_encoders")

        self.n_primitives = n_primitives
        self.latent_dim = latent_dim
        self.latent_pooling = latent_pooling
        self.demo_horizon = demo_horizon
        self.segment_demos = segment_demos
        self.separate_encoders = separate_encoders

        if segment_demos or separate_encoders:
            # K independent MLPs — each created sequentially so PyTorch's
            # default kaiming_uniform_ init produces unique weights per encoder
            # (the global RNG advances between nn.Linear constructions).
            if latent_pooling == 'conv':
                raise ValueError(
                    "segment_demos/separate_encoders not compatible "
                    "with conv latent_pooling")

            if segment_demos:
                if segment_length is not None:
                    base_len = segment_length
                else:
                    base_len = demo_horizon // n_primitives
                last_len = demo_horizon - (n_primitives - 1) * base_len
                self.segment_base_len = base_len
                # Per-encoder input dims: first K-1 get base_len, last gets remainder
                if latent_pooling == 'flat':
                    enc_input_dims = [input_dim * base_len] * (n_primitives - 1) + \
                                     [input_dim * last_len]
                else:  # mean or last
                    enc_input_dims = [input_dim] * n_primitives
            else:  # separate_encoders — full demo input per encoder
                if latent_pooling == 'flat':
                    enc_input_dims = [input_dim * demo_horizon] * n_primitives
                elif latent_pooling in ('mean', 'last'):
                    enc_input_dims = [input_dim] * n_primitives
                else:
                    raise ValueError(f"Unknown latent_pooling: {latent_pooling}")

            self.encoders = nn.ModuleList()
            for k in range(n_primitives):
                self.encoders.append(nn.Sequential(
                    nn.Linear(enc_input_dims[k], hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, latent_dim),
                ))
        else:
            if latent_pooling == 'flat':
                mlp_input_dim = input_dim * demo_horizon
            elif latent_pooling == 'mean':
                mlp_input_dim = input_dim
            elif latent_pooling == 'last':
                mlp_input_dim = input_dim
            elif latent_pooling == 'conv':
                self.temporal_conv = nn.Sequential(
                    nn.Conv1d(input_dim, hidden_dim, kernel_size=5,
                              stride=2, padding=2),
                    nn.GroupNorm(8, hidden_dim),
                    nn.GELU(),
                    nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5,
                              stride=2, padding=2),
                    nn.GroupNorm(8, hidden_dim),
                    nn.GELU(),
                )
                # compute reduced temporal length
                t_reduced = demo_horizon
                for _ in range(2):
                    t_reduced = (t_reduced + 2 * 2 - 5) // 2 + 1
                mlp_input_dim = hidden_dim * t_reduced
            else:
                raise ValueError(f"Unknown latent_pooling: {latent_pooling}")

            self.net = nn.Sequential(
                nn.Linear(mlp_input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, n_primitives * latent_dim),
            )

    def _pool(self, x):
        """Apply temporal pooling to (B, T, D) -> (B, F)."""
        if self.latent_pooling == 'flat':
            return x.reshape(x.shape[0], -1)
        elif self.latent_pooling == 'mean':
            return x.mean(dim=1)
        elif self.latent_pooling == 'last':
            return x[:, -1, :]
        elif self.latent_pooling == 'conv':
            x = x.transpose(1, 2)          # (B, D, T)
            x = self.temporal_conv(x)       # (B, hidden, T_reduced)
            return x.reshape(x.shape[0], -1)

    def forward(self, x):
        """
        x: (B, demo_horizon, obs_feat_dim)
        returns: (B, K, L)
        """
        if self.segment_demos:
            K = self.n_primitives
            base_len = self.segment_base_len

            zs = []
            for k in range(K):
                start = k * base_len
                end = (k + 1) * base_len if k < K - 1 else x.shape[1]
                zs.append(self.encoders[k](self._pool(x[:, start:end, :])))

            return torch.stack(zs, dim=1)  # (B, K, L)

        if self.separate_encoders:
            x_pooled = self._pool(x)
            return torch.stack(
                [self.encoders[k](x_pooled) for k in range(self.n_primitives)],
                dim=1)  # (B, K, L)

        z = self.net(self._pool(x))  # (B, K*L)
        return z.reshape(-1, self.n_primitives, self.latent_dim)


class PerceiverPrimitiveEncoder(nn.Module):
    """Encodes a demonstration trajectory into K groups of M latent tokens
    using learnable cross-attention queries (Perceiver-style).

    Each group of M queries attends to the full demo feature sequence and
    learns to extract different aspects of the task (e.g., approach direction,
    target object, grasp type).

    Input:  (B, demo_horizon, obs_feat_dim)
    Output: (B, K, M, L)
    """

    def __init__(self, input_dim, n_primitives, latent_dim,
                 n_latent_tokens=4, d_model=256, n_heads=4, n_layers=2,
                 demo_horizon=None):
        super().__init__()
        self.n_primitives = n_primitives
        self.latent_dim = latent_dim
        self.n_latent_tokens = n_latent_tokens
        self.demo_horizon = demo_horizon

        total_queries = n_primitives * n_latent_tokens
        self.queries = nn.Parameter(
            torch.randn(1, total_queries, d_model) * 0.02)
        self.input_proj = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.pos_emb = SinusoidalPosEmb(d_model)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer=decoder_layer,
            num_layers=n_layers,
        )

        self.output_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, latent_dim)

    def forward(self, x):
        """
        x: (B, demo_horizon, obs_feat_dim)
        returns: (B, K, M, L)
        """
        B, T, _ = x.shape
        memory = self.input_norm(self.input_proj(x))  # (B, T, d_model)

        # Add sinusoidal positional encoding so the cross-attention can
        # reason about temporal order of the demo.
        positions = torch.arange(T, device=x.device, dtype=torch.float32)
        pe = self.pos_emb(positions).unsqueeze(0)     # (1, T, d_model)
        memory = memory + pe

        queries = self.queries.expand(B, -1, -1)       # (B, K*M, d_model)

        z = self.decoder(queries, memory)  # (B, K*M, d_model)
        z = self.output_norm(z)
        z = self.output_proj(z)            # (B, K*M, L)

        return z.reshape(B, self.n_primitives, self.n_latent_tokens,
                         self.latent_dim)


def latent_decorrelation_loss(z):
    """Penalize covariance between primitive slots across the batch.

    Flattens K*L latent dimensions per sample, then penalizes off-diagonal
    entries of the cross-correlation matrix computed across the batch
    (VICReg-style). The off-diagonal blocks between different primitive
    slots capture cross-primitive redundancy.

    Args:
        z: (B, K, L) primitive latents
    Returns:
        scalar loss (0 when all K*L dimensions are uncorrelated across batch)
    """
    B = z.shape[0]
    # Flatten to (B, K*L) or (B, K*M*L) for multi-token latents
    z_flat = z.reshape(B, -1)
    D = z_flat.shape[1]
    # Center across batch
    z_centered = z_flat - z_flat.mean(dim=0, keepdim=True)
    # Cross-correlation matrix: (D, D)
    corr = (z_centered.T @ z_centered) / (B - 1)
    # Normalize to correlation (not just covariance)
    std = z_centered.std(dim=0, correction=1).clamp(min=1e-4)
    corr = corr / (std.unsqueeze(0) * std.unsqueeze(1))
    # Penalize off-diagonal entries
    mask = ~torch.eye(D, dtype=torch.bool, device=z.device)
    loss = corr[mask].pow(2).mean()
    return loss


class CompositionalDenoiser(nn.Module):
    """Architecture-agnostic wrapper that runs a base denoiser K times
    (once per primitive latent) and sums the outputs.

    For UNet:        concatenates z_k with global_cond before each call.
    For Transformer: projects z_k and prepends as a conditioning token.
    """

    def __init__(self, base_denoiser, n_primitives, latent_dim,
                 arch='unet', cond_dim=None, per_primitive_z_proj=False,
                 compose_norm='legacy', slot_dropout=0.0):
        super().__init__()
        self.base_denoiser = base_denoiser
        self.n_primitives = n_primitives
        self.latent_dim = latent_dim
        self.arch = arch
        # compose_norm: 'legacy' = raw sum, rescaled by K/S only when the
        # latent count S differs from n_primitives;
        # 'mean' = divide by the number of composed predictions; 'invsqrt' =
        # divide by its square root. slot_dropout > 0 drops each latent
        # independently per sample during training (always keeping >= 1), so
        # every latent subset must denoise on its own — this prevents the
        # slots from collapsing into duplicates.
        assert compose_norm in ('legacy', 'mean', 'invsqrt'), compose_norm
        assert slot_dropout == 0.0 or compose_norm != 'legacy', \
            "slot_dropout requires compose_norm='mean' or 'invsqrt' (the " \
            "legacy scaling is undefined under per-sample latent counts)"
        self.compose_norm = compose_norm
        self.slot_dropout = slot_dropout

        # Transformer needs a projection from latent_dim → cond_dim
        self.z_proj = None
        self.z_projs = None
        if arch == 'transformer' and cond_dim is not None:
            if per_primitive_z_proj:
                self.z_projs = nn.ModuleList([
                    nn.Linear(latent_dim, cond_dim)
                    for _ in range(n_primitives)
                ])
            else:
                self.z_proj = nn.Linear(latent_dim, cond_dim)

    def _project_z(self, z_k, idx):
        """Project latent z_k to conditioning dim using shared or per-primitive proj."""
        if self.z_projs is not None:
            proj_idx = idx % len(self.z_projs)
            return self.z_projs[proj_idx](z_k)
        return self.z_proj(z_k)

    def forward(self, x, timestep, z, global_cond=None, cond=None, **kwargs):
        """
        Args:
            x: (B, horizon, transition_dim) noisy trajectory
            z: (B, K, L) primitive latents
            timestep: (B,) diffusion timesteps
            global_cond: (B, cond_dim) for UNet
            cond: (B, T_cond, cond_dim) for Transformer
        Returns:
            eps_sum: same shape as x (sum of K primitive predictions)
        """
        S = z.shape[1]
        # Per-sample latent mask for stochastic-subset composition
        # (training only; eval always composes every latent).
        mask = None
        if self.training and self.slot_dropout > 0.0 and S > 1:
            keep = (torch.rand(z.shape[0], S, device=z.device)
                    >= self.slot_dropout).float()
            dead = keep.sum(dim=1) == 0
            if dead.any():
                revive = torch.randint(0, S, (int(dead.sum()),), device=z.device)
                keep[dead, revive] = 1.0
            mask = keep

        eps_sum = None
        for idx in range(S):  # iterate over actual K in tensor
            z_k = z[:, idx, :]  # (B, L)

            if self.arch == 'unet':
                z_flat = z_k.reshape(z_k.shape[0], -1)  # (B, L) or (B, M*L)
                if global_cond is not None:
                    combined = torch.cat([global_cond, z_flat], dim=-1)
                else:
                    combined = z_flat
                eps_k = self.base_denoiser(
                    x, timestep, global_cond=combined, **kwargs)
            else:  # transformer
                z_projected = self._project_z(z_k, idx)
                if z_projected.ndim == 2:
                    z_tokens = z_projected.unsqueeze(1)  # (B, 1, cond_dim)
                else:
                    z_tokens = z_projected  # (B, M, cond_dim)
                if cond is not None:
                    combined = torch.cat([z_tokens, cond], dim=1)
                else:
                    combined = z_tokens
                eps_k = self.base_denoiser(
                    x, timestep, cond=combined, **kwargs)

            if mask is not None:
                eps_k = eps_k * mask[:, idx].view(-1, *([1] * (eps_k.ndim - 1)))
            eps_sum = eps_k if eps_sum is None else eps_sum + eps_k

        if self.compose_norm == 'legacy':
            # Scale if actual K differs from n_primitives
            # (handles average_latents=False where z has N*K primitives)
            if S != self.n_primitives:
                eps_sum = eps_sum * (self.n_primitives / S)
        else:
            if mask is not None:
                n_eff = mask.sum(dim=1).clamp(min=1.0).view(
                    -1, *([1] * (eps_sum.ndim - 1)))
            else:
                n_eff = eps_sum.new_tensor(float(S))
            eps_sum = eps_sum / (n_eff if self.compose_norm == 'mean'
                                 else n_eff.sqrt())

        return eps_sum
