import torch
import torch.nn as nn
import einops
from einops.layers.torch import Rearrange
from torch.distributions import Bernoulli


from .helpers import (
    SinusoidalPosEmb,
    Downsample1d,
    Upsample1d,
    Conv1dBlock,
    Residual,
    PreNorm,
    LinearAttention,
)


class ResidualTemporalBlock(nn.Module):

    def __init__(self, inp_channels, out_channels, embed_dim, horizon, kernel_size=5,
                 latent_dim=None, use_film=False):
        super().__init__()
        self.use_film = use_film

        self.blocks = nn.ModuleList([
            Conv1dBlock(inp_channels, out_channels, kernel_size),
            Conv1dBlock(out_channels, out_channels, kernel_size),
        ])

        self.time_mlp = nn.Sequential(
            nn.Mish(),
            nn.Linear(embed_dim, out_channels),
            Rearrange('batch t -> batch t 1'),
        )

        # FiLM layers for latent conditioning (optional)
        if use_film and latent_dim is not None:
            self.film_scale = nn.Linear(latent_dim, out_channels)
            self.film_shift = nn.Linear(latent_dim, out_channels)
            # Initialize to identity transform: γ=1, β=0
            nn.init.zeros_(self.film_scale.weight)
            nn.init.zeros_(self.film_scale.bias)
            nn.init.zeros_(self.film_shift.weight)
            nn.init.zeros_(self.film_shift.bias)

        self.residual_conv = nn.Conv1d(inp_channels, out_channels, 1) \
            if inp_channels != out_channels else nn.Identity()

    def forward(self, x, t, latent=None):
        '''
            x : [ batch_size x inp_channels x horizon ]
            t : [ batch_size x embed_dim ]
            latent : [ batch_size x latent_dim ] (optional, for FiLM)
            returns:
            out : [ batch_size x out_channels x horizon ]
        '''
        out = self.blocks[0](x) + self.time_mlp(t)

        # Apply FiLM modulation if enabled
        if self.use_film and latent is not None:
            # γ = 1 + scale(z), β = shift(z) - residual form for stable init
            gamma = 1 + self.film_scale(latent).unsqueeze(-1)  # [B, C, 1]
            beta = self.film_shift(latent).unsqueeze(-1)
            out = gamma * out + beta

        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class TemporalUnet(nn.Module):

    def __init__(
        self,
        horizon,
        transition_dim,
        cond_dim,
        obs_cond_dim,
        dim=128,
        dim_mults=(1, 2, 4, 8),
        attention=False,
        returns_condition=True,
        condition_dropout=0.1,
        calc_energy=False,
        kernel_size=5,
        use_film=False,
        mask_obs_cond=None,
    ):
        super().__init__()

        self.use_film = use_film
        self.latent_dim = cond_dim if use_film else None
        self.obs_cond_dim = obs_cond_dim

        # obs_cond masking: remove target color/shape info to force latent usage
        # mask_obs_cond can be: None, 'target_attrs', 'all_targets', or list of dim indices
        self.mask_obs_cond = mask_obs_cond
        if mask_obs_cond == 'target_attrs':
            # Mask target colors (30-33, 44-47) and shapes (34-37, 48-51)
            self.obs_cond_mask_dims = list(range(30, 38)) + list(range(44, 52))
            print(f'[ models/temporal ] Masking target color/shape dims from obs_cond: {self.obs_cond_mask_dims}')
        elif mask_obs_cond == 'all_targets':
            # Mask all target info (positions, colors, shapes)
            self.obs_cond_mask_dims = list(range(24, 52))
            print(f'[ models/temporal ] Masking all target dims from obs_cond: {self.obs_cond_mask_dims}')
        elif isinstance(mask_obs_cond, (list, tuple)):
            self.obs_cond_mask_dims = list(mask_obs_cond)
            print(f'[ models/temporal ] Masking custom obs_cond dims: {self.obs_cond_mask_dims}')
        else:
            self.obs_cond_mask_dims = None

        dims = [transition_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))
        print(f'[ models/temporal ] Channel dimensions: {in_out}')
        if use_film:
            print(f'[ models/temporal ] Using FiLM conditioning for latent (dim={cond_dim})')

        if calc_energy:
            mish = False
            act_fn = nn.SiLU()
        else:
            mish = True
            act_fn = nn.Mish()

        time_dim = dim
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, dim * 4),
            nn.Mish(),
            nn.Linear(dim * 4, dim),
        )

        self.returns_condition = returns_condition
        self.condition_dropout = condition_dropout
        self.calc_energy = calc_energy
        if self.returns_condition:
            self.returns_mlp = nn.Sequential(
                        nn.Linear(1, dim),
                        act_fn,
                        nn.Linear(dim, dim * 4),
                        act_fn,
                        nn.Linear(dim * 4, dim),
                    )
            self.mask_dist = Bernoulli(probs=1-self.condition_dropout)
            # When using FiLM, latent (cond_dim) goes through FiLM, not concatenation
            if use_film:
                embed_dim = time_dim + obs_cond_dim
            else:
                embed_dim = time_dim + cond_dim + obs_cond_dim
        else:
            embed_dim = dim

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)

            self.downs.append(nn.ModuleList([
                ResidualTemporalBlock(dim_in, dim_out, embed_dim=embed_dim, horizon=horizon,
                                      latent_dim=self.latent_dim, use_film=use_film),
                ResidualTemporalBlock(dim_out, dim_out, embed_dim=embed_dim, horizon=horizon,
                                      latent_dim=self.latent_dim, use_film=use_film),
                Residual(PreNorm(dim_out, LinearAttention(dim_out))) if attention else nn.Identity(),
                Downsample1d(dim_out) if not is_last else nn.Identity()
            ]))

            if not is_last:
                horizon = horizon // 2

        mid_dim = dims[-1]
        self.mid_block1 = ResidualTemporalBlock(mid_dim, mid_dim, embed_dim=embed_dim, horizon=horizon,
                                                latent_dim=self.latent_dim, use_film=use_film)
        self.mid_attn = Residual(PreNorm(mid_dim, LinearAttention(mid_dim))) if attention else nn.Identity()
        self.mid_block2 = ResidualTemporalBlock(mid_dim, mid_dim, embed_dim=embed_dim, horizon=horizon,
                                                latent_dim=self.latent_dim, use_film=use_film)

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = ind >= (num_resolutions - 1)

            self.ups.append(nn.ModuleList([
                ResidualTemporalBlock(dim_out * 2, dim_in, embed_dim=embed_dim, horizon=horizon,
                                      latent_dim=self.latent_dim, use_film=use_film),
                ResidualTemporalBlock(dim_in, dim_in, embed_dim=embed_dim, horizon=horizon,
                                      latent_dim=self.latent_dim, use_film=use_film),
                Residual(PreNorm(dim_in, LinearAttention(dim_in))) if attention else nn.Identity(),
                Upsample1d(dim_in) if not is_last else nn.Identity()
            ]))

            if not is_last:
                horizon = horizon * 2

        self.final_conv = nn.Sequential(
            Conv1dBlock(dim, dim, kernel_size=5),
            nn.Conv1d(dim, transition_dim, 1),
        )

        resnet18 = torch.hub.load('pytorch/vision:v0.10.0', 'resnet18', pretrained=True)
        self.resnet18 = torch.nn.Sequential(*list(resnet18.children())[:-1])

    def forward(self, x, cond, time, dummy_cond=None, cond_obs=None, cond_im=None, use_dropout=True, force_dropout=False):
        '''
            x : [ batch x horizon x transition ] # full trajectory where first state matches cond_obs
            cond: [ batch x cond_dim ] # latent/text embedding
            dummy_cond: [ batch x cond_dim ] # empty/zero conditioning for CFG
            cond_obs: [ batch x transition ] # first state
            cond_im: [ batch x C x H x W ] # first state image (optional)
        '''
        x = einops.rearrange(x, 'b h t -> b t h')
        if cond_obs is None:
            cond_obs = torch.zeros(x.shape[0], self.obs_cond_dim, device=x.device, dtype=x.dtype)

        t = self.time_mlp(time)

        # Handle conditioning dropout for classifier-free guidance
        input_cond = cond
        if self.returns_condition:
            assert dummy_cond is not None
            if use_dropout:
                if (self.mask_dist.sample(sample_shape=(dummy_cond.size(0), 1)).detach().cpu().numpy().flatten()[0] == 0.0):
                    input_cond = dummy_cond
            if force_dropout:
                input_cond = dummy_cond

        # Handle optional image conditioning
        if cond_im is not None:
            cond_obs = torch.cat([cond_obs, self.resnet18(cond_im).squeeze(2,3)], dim=-1)

        # Apply obs_cond masking to remove target-identifying information
        if self.obs_cond_mask_dims is not None and cond_obs is not None:
            cond_obs = cond_obs.clone()
            cond_obs[:, self.obs_cond_mask_dims] = 0.0

        # Build the embedding that gets concatenated
        if self.use_film:
            # FiLM: latent goes through FiLM layers, only time + obs are concatenated
            t = torch.cat([t, cond_obs], dim=-1)
            latent = input_cond  # Latent passed separately for FiLM
        else:
            # Original: concatenate everything
            t = torch.cat([t, input_cond, cond_obs], dim=-1)
            latent = None

        h = []

        for resnet, resnet2, attn, downsample in self.downs:
            x = resnet(x, t, latent)
            x = resnet2(x, t, latent)
            x = attn(x)
            h.append(x)
            x = downsample(x)

        x = self.mid_block1(x, t, latent)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t, latent)

        for resnet, resnet2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = resnet(x, t, latent)
            x = resnet2(x, t, latent)
            x = attn(x)
            x = upsample(x)

        x = self.final_conv(x)

        x = einops.rearrange(x, 'b t h -> b h t')
        return x


class MLPnet(nn.Module):
    """shapes experiments"""
      
    def __init__(
        self,
        transition_dim=None,
        cond_dim=None,
        dim=128,
        returns_condition=True,
        condition_dropout=0.1,
        calc_energy=False,
        *args, **kwargs
    ):
        super().__init__()

        if calc_energy:
            act_fn = nn.SiLU()
        else:
            act_fn = nn.Mish()

        self.time_dim = dim
        self.returns_dim = dim

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, dim * 4),
            act_fn,
            nn.Linear(dim * 4, dim),
        )

        self.returns_condition = returns_condition
        self.condition_dropout = condition_dropout
        self.calc_energy = calc_energy
        self.transition_dim = transition_dim
        # self.action_dim = transition_dim - cond_dim

        if self.returns_condition:
            self.returns_mlp = nn.Sequential(
                        nn.Linear(1, dim),
                        act_fn,
                        nn.Linear(dim, dim * 4),
                        act_fn,
                        nn.Linear(dim * 4, dim),
                    )
            self.mask_dist = Bernoulli(probs=1-self.condition_dropout)
            # embed_dim = 2*dim
            embed_dim = dim
        else:
            embed_dim = dim

        self.mlp = nn.Sequential(
                        nn.Linear(embed_dim + cond_dim + transition_dim, 1024),
                        act_fn,
                        nn.Linear(1024, 1024),
                        act_fn,
                        nn.Linear(1024, transition_dim),
                    )

    def forward(self, x, cond, time, dummy_cond=None, cond_obs=None, cond_im=None, use_dropout=True, force_dropout=False):
        '''
            x : [ batch x action ]
            cond: [batch x state]
            dummy_cond : [batch x state]
        '''
        # Assumes horizon = 1
        t = self.time_mlp(time)

        input_cond = cond

        if self.returns_condition: #sample (dropout) and maybe use dummy_cond
            assert dummy_cond is not None
            if use_dropout:
                if (self.mask_dist.sample(sample_shape=(dummy_cond.size(0), 1)).detach().cpu().numpy().flatten()[0] == 0.0): #10% replace with fake cond 
                    input_cond = dummy_cond
            if force_dropout:
                input_cond = dummy_cond #replace with fake cond
        inp = torch.cat([t, input_cond, x], dim=-1)
        out  = self.mlp(inp)

        if self.calc_energy:
            energy = ((out - x) ** 2).mean()
            grad = torch.autograd.grad(outputs=energy, inputs=x, create_graph=True)
            return grad[0]
        else:
            return out
