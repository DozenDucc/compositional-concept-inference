from collections import namedtuple
import numpy as np
import torch
from torch import nn

import diffuser.utils as utils
from .helpers import (
    cosine_beta_schedule,
    extract,
    apply_conditioning,
    Losses,
)

Sample = namedtuple('Sample', 'trajectories values chains')


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.scale * grad_output, None


def _grad_reverse(x, scale=1.0):
    return _GradReverse.apply(x, scale)


@torch.no_grad()
def default_sample_fn(model, x, cond, t, dummy_cond=None, cond_obs=None, cond_im=None, compose=False):
    model_mean, _, model_log_variance = model.p_mean_variance(x=x, cond=cond, t=t, dummy_cond=dummy_cond, cond_obs=cond_obs, cond_im=cond_im, compose=compose)
    model_std = torch.exp(0.5 * model_log_variance)

    # no noise when t == 0
    noise = torch.randn_like(x)
    noise[t == 0] = 0

    values = torch.zeros(len(x), device=x.device)
    return model_mean + model_std * noise, values


def sort_by_values(x, values):
    inds = torch.argsort(values, descending=True)
    x = x[inds]
    values = values[inds]
    return x, values


def make_timesteps(batch_size, i, device):
    t = torch.full((batch_size,), i, device=device, dtype=torch.long)
    return t


class GaussianDiffusion(nn.Module):
    def __init__(self, model, horizon, observation_dim, action_dim, n_timesteps=1000,
        loss_type='l1', clip_denoised=False, predict_epsilon=True,
        action_weight=1.0, loss_discount=1.0, loss_weights=None, returns_condition=True,
        # condition_guidance_w=None,
        condition_guidance_w=1.0,
        primitive_encoder=None,
        use_encoder_cond=False,
        task_loss_weight=0.0,
        latent_dim=None,
        hardcode_latents=False,
        average_latents=False,
        use_discrete_latents=False,
        latent_corr_weight=0.0,
        latent_adv_weight=0.0,
        latent_adv_hidden_dim=128,
        latent_adv_update_every=1,
        late_timestep_weight=1.0,
        late_timestep_linear_steps=0,
        mid_timestep_weight=1.0,
        mid_timestep_start=None,
        mid_timestep_end=None,
    ):
        super().__init__()
        self.horizon = horizon
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.transition_dim = observation_dim + action_dim
        self.model = model
        self.returns_condition = returns_condition
        self.condition_guidance_w = condition_guidance_w
        self.primitive_encoder = primitive_encoder
        self.use_encoder_cond = use_encoder_cond
        self.hardcode_latents = hardcode_latents
        self.average_latents = average_latents
        self.use_discrete_latents = use_discrete_latents
        self.latent_corr_weight = float(latent_corr_weight or 0.0)
        self.latent_adv_weight = float(latent_adv_weight or 0.0)
        self.latent_adv_hidden_dim = int(latent_adv_hidden_dim or 0)
        self.latent_adv_update_every = int(latent_adv_update_every or 1)
        self.n_primitives = int(getattr(model, "n_primitives", 1) or 1)
        self.latent_predictor = None
        if self.latent_adv_weight > 0 and latent_dim is not None and self.n_primitives > 1:
            predictor_in_dim = (self.n_primitives - 1) * int(latent_dim)
            predictor_hidden = max(1, int(self.latent_adv_hidden_dim))
            self.latent_predictor = nn.Sequential(
                nn.Linear(predictor_in_dim, predictor_hidden),
                nn.ReLU(),
                nn.Linear(predictor_hidden, int(latent_dim)),
            )
        if self.hardcode_latents:
            if not self.use_encoder_cond:
                raise ValueError("hardcode_latents requires use_encoder_cond=True")
            if latent_dim is None:
                raise ValueError("hardcode_latents requires latent_dim to be set")
            n_primitives = getattr(model, "n_primitives", None)
            if n_primitives is not None and n_primitives != 2:
                raise ValueError("hardcode_latents requires n_primitives=2")
            if latent_dim not in (1, 4):
                raise ValueError("hardcode_latents requires latent_dim=1 or latent_dim=4")
            if latent_dim == 1:
                # Task mapping: 0=yellow, 1=red, 2=purple, 3=green, 4=bowl, 5=cube
                # Colors are encoded on primitive 0; shapes on primitive 1.
                hardcoded = torch.tensor(
                    [
                        [[-1.0], [0.0]],   # yellow
                        [[1.0], [0.0]],    # red
                        [[-0.5], [0.0]],   # purple
                        [[0.5], [0.0]],    # green
                        [[0.0], [1.0]],    # bowl
                        [[0.0], [-1.0]],   # cube
                    ],
                    dtype=torch.float32,
                )
            else:
                # Task mapping: 0=yellow, 1=red, 2=purple, 3=green, 4=bowl, 5=cube
                # Color order: red, yellow, purple, green
                # Shape order: cube, cone, sphere, bowl
                color_zero = [0.0, 0.0, 0.0, 0.0]
                shape_zero = [0.0, 0.0, 0.0, 0.0]
                hardcoded = torch.tensor(
                    [
                        [[0.0, 1.0, 0.0, 0.0], shape_zero],  # yellow
                        [[1.0, 0.0, 0.0, 0.0], shape_zero],  # red
                        [[0.0, 0.0, 1.0, 0.0], shape_zero],  # purple
                        [[0.0, 0.0, 0.0, 1.0], shape_zero],  # green
                        [color_zero, [0.0, 0.0, 0.0, 1.0]],  # bowl
                        [color_zero, [1.0, 0.0, 0.0, 0.0]],  # cube
                    ],
                    dtype=torch.float32,
                )
            if hasattr(self, "hardcoded_latents_table"):
                delattr(self, "hardcoded_latents_table")
            self.register_buffer("hardcoded_latents_table", hardcoded)
        else:
            self.hardcoded_latents_table = None

        # Task prediction auxiliary loss
        self.task_loss_weight = task_loss_weight
        self.task_predictor = None
        if task_loss_weight > 0 and latent_dim is not None:
            from .compositional import TaskPredictor
            self.task_predictor = TaskPredictor(latent_dim, n_tasks=6)
            print(f'[ models/diffusion ] Task predictor enabled with weight={task_loss_weight}')

        betas = cosine_beta_schedule(n_timesteps)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])

        self.n_timesteps = int(n_timesteps)
        self.clip_denoised = clip_denoised
        self.predict_epsilon = predict_epsilon

        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)

        ## log calculation clipped because the posterior variance
        ## is 0 at the beginning of the diffusion chain
        self.register_buffer('posterior_log_variance_clipped',
            torch.log(torch.clamp(posterior_variance, min=1e-20)))
        self.register_buffer('posterior_mean_coef1',
            betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2',
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod))

        ## get loss coefficients and initialize objective
        loss_weights = self.get_loss_weights(action_weight, loss_discount, loss_weights)
        self.loss_fn = Losses[loss_type](loss_weights, self.action_dim)
        self.late_timestep_weight = late_timestep_weight
        self.late_timestep_linear_steps = int(late_timestep_linear_steps or 0)
        self.mid_timestep_weight = float(mid_timestep_weight) if mid_timestep_weight is not None else 1.0
        self.mid_timestep_start = None if mid_timestep_start is None else int(mid_timestep_start)
        self.mid_timestep_end = None if mid_timestep_end is None else int(mid_timestep_end)
        timestep_weights = None
        has_mid = (
            self.mid_timestep_start is not None
            and self.mid_timestep_end is not None
            and self.mid_timestep_weight != 1.0
        )
        has_late = late_timestep_weight is not None and late_timestep_weight != 1.0
        has_late_linear = self.late_timestep_linear_steps > 0 and has_late
        if has_mid or has_late:
            timestep_weights = torch.ones(self.n_timesteps, dtype=torch.float32)
            if has_mid:
                start = max(0, min(self.mid_timestep_start, self.n_timesteps - 1))
                end = max(0, min(self.mid_timestep_end, self.n_timesteps - 1))
                if end < start:
                    start, end = end, start
                timestep_weights[start:end + 1] = float(self.mid_timestep_weight)
            if has_late_linear:
                n = min(self.late_timestep_linear_steps, self.n_timesteps)
                ramp = torch.linspace(1.0, float(late_timestep_weight), steps=n)
                timestep_weights[-n:] = ramp
            elif has_late:
                timestep_weights[-1] = float(late_timestep_weight)

        if timestep_weights is not None:
            self.register_buffer('timestep_weights', timestep_weights)
        else:
            self.timestep_weights = None


    def discretize_latents(self, logits, return_probs=False):
        """
        Straight-through one-hot discretization: forward uses argmax one-hot, backward uses softmax probs.
        """
        probs = torch.softmax(logits, dim=-1)
        hard = torch.nn.functional.one_hot(
            probs.argmax(dim=-1),
            num_classes=probs.shape[-1],
        ).to(dtype=probs.dtype, device=probs.device)
        hard_st = (hard - probs).detach() + probs
        if return_probs:
            return hard_st, probs
        return hard_st

    def get_loss_weights(self, action_weight, discount, weights_dict):
        '''
            sets loss coefficients for trajectory

            action_weight   : float
                coefficient on first action loss
            discount   : float
                multiplies t^th timestep of trajectory loss by discount**t
            weights_dict    : dict
                { i: c } multiplies dimension i of observation loss by c
        '''
        self.action_weight = action_weight

        dim_weights = torch.ones(self.transition_dim, dtype=torch.float32)

        ## set loss coefficients for dimensions of observation
        if weights_dict is None: weights_dict = {}
        for ind, w in weights_dict.items():
            dim_weights[self.action_dim + ind] *= w

        ## decay loss with trajectory timestep: discount**t
        discounts = discount ** torch.arange(self.horizon, dtype=torch.float)
        discounts = discounts / discounts.mean()
        loss_weights = torch.einsum('h,t->ht', discounts, dim_weights)

        ## manually set a0 weight
        loss_weights[0, :self.action_dim] = action_weight
        return loss_weights

    def _latent_cross_corr_loss(self, z, eps=1e-6):
        if z.dim() != 3:
            return z.new_tensor(0.0)
        b, k, _ = z.shape
        if b < 2 or k < 2:
            return z.new_tensor(0.0)
        z_centered = z - z.mean(dim=0, keepdim=True)
        z_std = z_centered.std(dim=0, keepdim=True) + eps
        z_norm = z_centered / z_std
        corr = torch.einsum('bkl,bjl->kjl', z_norm, z_norm) / float(b)
        eye = torch.eye(k, device=z.device, dtype=z.dtype).unsqueeze(-1)
        off_diag = (corr - eye) * (1 - eye)
        return off_diag.pow(2).mean()

    def _latent_adversary_loss(self, z):
        if self.latent_predictor is None or z.dim() != 3:
            return z.new_tensor(0.0)
        b, k, l = z.shape
        if k < 2:
            return z.new_tensor(0.0)
        losses = []
        for j in range(k):
            idx = [i for i in range(k) if i != j]
            z_other = z[:, idx, :].reshape(b, -1)
            z_target = z[:, j, :].detach()
            pred = self.latent_predictor(_grad_reverse(z_other, scale=1.0))
            losses.append(nn.functional.mse_loss(pred, z_target))
        return torch.stack(losses).mean()

    def encode_latents(self, x_start, dummy_cond, encoder_input=None):
        """
        Compute primitive latents from the clean (normalized) trajectory.
        Returns cond (latents) and a matching dummy_cond.
        """
        encoder_input = x_start if encoder_input is None else encoder_input
        cond_z = self.primitive_encoder(encoder_input)
        if self.use_discrete_latents:
            cond_z = self.discretize_latents(cond_z)
        latent_dim = cond_z.shape[-1]
        if dummy_cond is None or dummy_cond.shape[-1] != latent_dim:
            dummy_cond = torch.zeros(cond_z.shape[0], latent_dim, device=cond_z.device, dtype=cond_z.dtype)
        return cond_z, dummy_cond

    def hardcoded_latents_from_labels(self, task_labels, device=None, dtype=None):
        if not self.hardcode_latents or self.hardcoded_latents_table is None:
            raise ValueError("hardcoded_latents_from_labels called without hardcode_latents enabled")
        labels = task_labels.view(-1).long()
        if labels.numel() == 0:
            raise ValueError("task_labels is empty")
        max_label = int(labels.max().item())
        min_label = int(labels.min().item())
        if min_label < 0 or max_label >= self.hardcoded_latents_table.shape[0]:
            raise ValueError(f"task_labels out of range: min={min_label}, max={max_label}")
        device = device or labels.device
        dtype = dtype or torch.float32
        table = self.hardcoded_latents_table.to(device=device, dtype=dtype)
        return table[labels]

    #------------------------------------------ sampling ------------------------------------------#

    def predict_start_from_noise(self, x_t, t, noise):
        '''
            if self.predict_epsilon, model output is (scaled) noise;
            otherwise, model predicts x0 directly
        '''
        if self.predict_epsilon:
            return (
                extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
            )
        else:
            return noise

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
            extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped


    def p_mean_variance(self, x, cond, t, dummy_cond=None, cond_obs=None, cond_im=None, compose=False):
        if self.returns_condition:
            epsilon_uncond = self.model(x, cond, t, dummy_cond, cond_obs, cond_im, force_dropout=True)
            if not compose:
                # epsilon could be epsilon or x0 itself
                epsilon_cond = self.model(x, cond, t, dummy_cond, cond_obs, cond_im, use_dropout=False)
                epsilon = epsilon_uncond + self.condition_guidance_w*(epsilon_cond - epsilon_uncond)
            elif isinstance(self.condition_guidance_w, float): # multiple cond composition same weight for all
                sum_epsilon_diff = -epsilon_uncond * len(cond)
                for c in cond:
                    sum_epsilon_diff += self.model(x, c.reshape(1,-1), t, dummy_cond, cond_obs, cond_im, use_dropout=False)
                epsilon = epsilon_uncond + (self.condition_guidance_w * sum_epsilon_diff)
            else: # multiple cond composition learned weights
                epsilon_diffs = []
                for c in cond:
                    epsilon_diffs.append(self.model(x, c.reshape(1,-1), t, dummy_cond, cond_obs, cond_im, use_dropout=False) - epsilon_uncond)
                epsilon_diffs = torch.stack(epsilon_diffs, dim=0).squeeze()
                if self.horizon > 1:
                    epsilon = epsilon_uncond + torch.sum(self.condition_guidance_w.reshape(-1,1,1) * epsilon_diffs, dim=0)          
                else:
                    epsilon = epsilon_uncond + torch.sum(self.condition_guidance_w.reshape(-1,1) * epsilon_diffs, dim=0)          
        else:
            epsilon = self.model(x, cond, t)

        t = t.detach().to(torch.int64)        
        x_recon = self.predict_start_from_noise(x, t=t, noise=epsilon) #classifier-free guidance

        if self.clip_denoised:
            x_recon.clamp_(-1., 1.)
        else:
            assert RuntimeError()

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(
                x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_variance, posterior_log_variance

    @torch.no_grad()
    def p_sample_loop(self, shape, cond, dummy_cond=None, verbose=True, return_chain=False, sample_fn=default_sample_fn, history_cond=None, **sample_kwargs):
        device = self.betas.device

        batch_size = shape[0]
        x = torch.randn(shape, device=device)
        apply_conditioning(x, cond, self.action_dim)

        chain = [x] if return_chain else None
        progress = utils.Progress(self.n_timesteps) if verbose else utils.Silent()
        for i in reversed(range(0, self.n_timesteps)):
            t = make_timesteps(batch_size, i, device)
            x, values = sample_fn(self, x, cond, t, dummy_cond, **sample_kwargs)
            apply_conditioning(x, cond, self.action_dim)

            progress.update({'t': i, 'vmin': values.min().item(), 'vmax': values.max().item()})
            if return_chain: chain.append(x)

        progress.stamp()

        x, values = sort_by_values(x, values)
        if return_chain: chain = torch.stack(chain, dim=1)
        return Sample(x, values, chain)

    @torch.no_grad()
    def conditional_sample(self, cond, dummy_cond=None, horizon=None, history_cond=None, **sample_kwargs):
        '''
            conditions : [ (time, state), ... ]
                         dim 1 x batch_size x feat_dim?
        '''
        device = self.betas.device
        batch_size = cond.shape[0]
        horizon = horizon or self.horizon
        if horizon > 1:
            shape = (batch_size, horizon, self.transition_dim)
        else:
            shape = (batch_size, self.transition_dim)

        return self.p_sample_loop(shape, cond, dummy_cond, history_cond=history_cond, **sample_kwargs)

    #------------------------------------------ training ------------------------------------------#

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        sample = (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

        return sample

    def p_losses(self, x_start, cond, t, dummy_cond=None, cond_obs=None, cond_im=None, invert_model=False, demo_scale=1.0):
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        x_noisy = apply_conditioning(x_noisy, cond, self.action_dim)
        if not invert_model:
            x_recon = self.model(x_noisy, cond, t, dummy_cond, cond_obs, cond_im)
            x_recon = apply_conditioning(x_recon, cond, self.action_dim)
        elif cond.shape[0] == 1: #single learned condition
            epsilon_uncond = self.model(x_noisy, cond, t, dummy_cond, cond_obs, cond_im, force_dropout=True)
            epsilon_cond = self.model(x_noisy, cond, t, dummy_cond, cond_obs, cond_im, use_dropout=False)
            epsilon_diff = epsilon_cond - epsilon_uncond
            x_recon = epsilon_uncond + (self.condition_guidance_w * epsilon_diff)
        elif isinstance(self.condition_guidance_w, float): # multiple cond composition same weight for all
            epsilon_uncond = self.model(x_noisy, cond, t, dummy_cond, cond_obs, cond_im, force_dropout=True)
            sum_epsilon_diff = -epsilon_uncond * len(cond)
            for c in cond:
                sum_epsilon_diff += self.model(x_noisy, c.reshape(1,-1), t, dummy_cond, cond_obs, cond_im, use_dropout=False)
            x_recon = epsilon_uncond + (self.condition_guidance_w * sum_epsilon_diff)
        else: # multiple cond composition learned weights
            epsilon_uncond = self.model(x_noisy, cond, t, dummy_cond, cond_obs, cond_im, force_dropout=True)
            epsilon_diffs = []
            for c in cond:
                epsilon_diffs.append(self.model(x_noisy, c.reshape(1,-1), t, dummy_cond, cond_obs, cond_im, use_dropout=False) - epsilon_uncond)
            epsilon_diffs = torch.stack(epsilon_diffs, dim=0).squeeze()
            if self.horizon > 1:
                x_recon = epsilon_uncond + torch.sum(self.condition_guidance_w.reshape(-1,1,1) * epsilon_diffs, dim=0)
            else:
                x_recon = epsilon_uncond + torch.sum(self.condition_guidance_w.reshape(-1,1) * epsilon_diffs, dim=0)

        if demo_scale != 1.0:
            x_recon = x_recon * demo_scale

        assert noise.shape == x_recon.shape

        if self.predict_epsilon: #noise
            loss, info = self.loss_fn(x_recon, noise)
        else: #x0
            loss, info = self.loss_fn(x_recon, x_start)

        return loss, info


    def loss(self, x, cond, dummy_cond=None, cond_obs=None, task_labels=None, cond_im=None, invert_model=False):
        batch_size = len(x)
        if self.timestep_weights is not None:
            t = torch.multinomial(self.timestep_weights, batch_size, replacement=True).to(x.device).long()
        else:
            t = torch.randint(0, self.n_timesteps, (batch_size,), device=x.device).long()
        demo_scale = 1.0
        latent_for_task_loss = None
        if self.hardcode_latents:
            if task_labels is None:
                raise ValueError("hardcode_latents=True requires task_labels")
            cond = self.hardcoded_latents_from_labels(task_labels, device=x.device, dtype=x.dtype)
            if dummy_cond is None or dummy_cond.shape[-1] != cond.shape[-1]:
                dummy_cond = torch.zeros(cond.shape[0], cond.shape[-1], device=cond.device, dtype=cond.dtype)
            latent_for_task_loss = cond
        elif self.use_encoder_cond and self.primitive_encoder is not None:
            if torch.is_tensor(cond) and cond.dim() == 4:
                n_demos = cond.shape[1]
                # cond: [B, N, H, D] demos; encode each and concatenate latents
                zs = []
                for i in range(cond.shape[1]):
                    z_i = self.primitive_encoder(cond[:, i])
                    if self.use_discrete_latents:
                        z_i = self.discretize_latents(z_i)
                    zs.append(z_i)
                if self.average_latents:
                    # Mean pool latents per head: [B, N, K, L] -> [B, K, L]
                    z_stack = torch.stack(zs, dim=1)
                    cond = z_stack.mean(dim=1)
                    demo_scale = 1.0
                else:
                    cond = torch.cat(zs, dim=1)
                    if n_demos > 0:
                        demo_scale = 1.0 / float(n_demos)
                latent_dim = cond.shape[-1]
                if dummy_cond is None or dummy_cond.shape[-1] != latent_dim:
                    dummy_cond = torch.zeros(cond.shape[0], latent_dim, device=cond.device, dtype=cond.dtype)
                latent_for_task_loss = cond
            else:
                encoder_input = x
                if torch.is_tensor(cond) and cond.dim() == 3:
                    encoder_input = cond
                cond, dummy_cond = self.encode_latents(x, dummy_cond, encoder_input=encoder_input)
                latent_for_task_loss = cond

        corr_loss = None
        adv_loss = None
        if self.latent_corr_weight > 0 and torch.is_tensor(cond) and cond.dim() == 3:
            corr_loss = self._latent_cross_corr_loss(cond)
        if self.latent_adv_weight > 0 and torch.is_tensor(cond) and cond.dim() == 3:
            adv_loss = self._latent_adversary_loss(cond)

        diffusion_loss, info = self.p_losses(x, cond, t, dummy_cond, cond_obs, cond_im, invert_model, demo_scale=demo_scale)
        total_loss = diffusion_loss
        if corr_loss is not None:
            info['latent_corr_loss'] = corr_loss.item()
            total_loss = total_loss + (self.latent_corr_weight * corr_loss)
        if adv_loss is not None:
            info['latent_adv_loss'] = adv_loss.item()
            total_loss = total_loss + (self.latent_adv_weight * adv_loss)

        # Add task prediction auxiliary loss
        if self.task_predictor is not None and task_labels is not None and latent_for_task_loss is not None:
            task_logits = self.task_predictor(latent_for_task_loss)
            # Ensure task_labels is long dtype for cross_entropy
            task_labels = task_labels.long()
            task_loss = nn.functional.cross_entropy(task_logits, task_labels)
            info['task_loss'] = task_loss.item()
            info['task_acc'] = (task_logits.argmax(dim=1) == task_labels).float().mean().item()
            total_loss = total_loss + self.task_loss_weight * task_loss
            info['diffusion_loss'] = diffusion_loss.item()
            return total_loss, info

        return total_loss, info

    def load_state_dict(self, state_dict, strict=True):
        """
        Allow checkpoints to include or omit timestep_weights without failing.
        """
        result = super().load_state_dict(state_dict, strict=False)
        if strict:
            missing = [
                k for k in result.missing_keys
                if k != "timestep_weights" and not k.startswith("latent_predictor.")
            ]
            unexpected = [
                k for k in result.unexpected_keys
                if k != "timestep_weights" and not k.startswith("latent_predictor.")
            ]
            if missing or unexpected:
                raise RuntimeError(
                    "Error(s) in loading state_dict for GaussianDiffusion:\n"
                    f"\tMissing key(s): {missing}\n"
                    f"\tUnexpected key(s): {unexpected}"
                )
        return result


    def forward(self, cond, dummy_cond=None, history_cond=None, *args, **kwargs):
        return self.conditional_sample(cond, dummy_cond, history_cond=history_cond, *args, **kwargs)
