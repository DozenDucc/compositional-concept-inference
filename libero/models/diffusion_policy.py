from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.normalizer import LinearNormalizer
from models.unet1d import ConditionalUnet1D
from models.transformer import TransformerForDiffusion
from models.vision_encoder import MultiImageObsEncoder
from utils.helpers import dict_apply


class DiffusionPolicy(nn.Module):
    def __init__(self,
                 shape_meta: dict,
                 obs_encoder: MultiImageObsEncoder,
                 noise_scheduler,
                 horizon=16,
                 n_obs_steps=2,
                 n_action_steps=8,
                 num_inference_steps=None,
                 arch='unet',
                 # UNet params
                 diffusion_step_embed_dim=128,
                 down_dims=(256, 512, 1024),
                 kernel_size=5,
                 n_groups=8,
                 cond_predict_scale=True,
                 # Transformer params
                 n_layer=8,
                 n_cond_layers=0,
                 n_head=4,
                 n_emb=256,
                 p_drop_emb=0.0,
                 p_drop_attn=0.3,
                 causal_attn=True,
                 # Timestep sampling
                 timestep_sampling='uniform',
                 timestep_bias_power=1.0,
                 # Compositional model
                 n_primitives=0,
                 latent_dim=8,
                 latent_pooling='flat',
                 compose_n_demos=0,
                 average_latents=False,
                 compose_norm='legacy',
                 slot_dropout=0.0,
                 demo_obs_horizon=None,
                 encoder_hidden_dim=512,
                 segment_demos=False,
                 segment_length=None,
                 separate_encoders=False,
                 per_primitive_z_proj=False,
                 encoder_type='mlp',
                 n_latent_tokens=4,
                 perceiver_d_model=256,
                 perceiver_n_heads=4,
                 perceiver_n_layers=2,
                 latent_decorr_weight=0.0,
                 obs_image_dropout=0.0,
                 # Separate residual dropout
                 p_drop_residual=None,
                 # EDM noise schedule
                 noise_schedule_type='ddpm',
                 edm_sigma_min=0.002,
                 edm_sigma_max=80.0,
                 edm_sigma_data=0.5,
                 edm_p_mean=-1.2,
                 edm_p_std=1.2,
                 edm_rho=7.0,
                 edm_use_heun=True):
        super().__init__()

        action_shape = shape_meta['action']['shape']
        assert len(action_shape) == 1
        action_dim = action_shape[0]

        obs_feature_dim = obs_encoder.output_shape()[0]

        self.obs_encoder = obs_encoder
        self.obs_image_dropout = obs_image_dropout

        # Compute image feature dim (for selective dropout)
        self._img_feature_dim = obs_feature_dim - sum(
            s[0] for k, s in obs_encoder.key_shape_map.items()
            if k in obs_encoder.low_dim_keys
        )
        self.arch = arch
        self.compositional = n_primitives > 0
        self.n_primitives = n_primitives
        self.latent_decorr_weight = latent_decorr_weight
        self.compose_n_demos = compose_n_demos
        self.average_latents = average_latents
        if encoder_type not in ('mlp', 'perceiver'):
            raise ValueError(f"Unknown encoder_type: {encoder_type}")
        # Conditioning tokens contributed by each latent
        n_latent_tokens_eff = (n_latent_tokens if encoder_type == 'perceiver'
                               else 1)

        # Build base denoiser
        if arch == 'unet':
            global_cond_dim = obs_feature_dim * n_obs_steps
            if n_primitives > 0:
                global_cond_dim += latent_dim * n_latent_tokens_eff
            base_denoiser = ConditionalUnet1D(
                input_dim=action_dim,
                global_cond_dim=global_cond_dim,
                diffusion_step_embed_dim=diffusion_step_embed_dim,
                down_dims=list(down_dims),
                kernel_size=kernel_size,
                n_groups=n_groups,
                cond_predict_scale=cond_predict_scale
            )
        elif arch == 'transformer':
            transformer_n_obs_steps = n_obs_steps
            # Latent tokens are prepended between timestep and obs in the
            # CompositionalDenoiser. They're task-level conditioning and
            # should be visible to every action, not gated by the causal
            # memory mask.
            n_global_cond_tokens = 0
            if n_primitives > 0:
                transformer_n_obs_steps += n_latent_tokens_eff
                n_global_cond_tokens += n_latent_tokens_eff
            base_denoiser = TransformerForDiffusion(
                input_dim=action_dim,
                output_dim=action_dim,
                horizon=horizon,
                n_obs_steps=transformer_n_obs_steps,
                cond_dim=obs_feature_dim,
                n_layer=n_layer,
                n_head=n_head,
                n_emb=n_emb,
                p_drop_emb=p_drop_emb,
                p_drop_attn=p_drop_attn,
                causal_attn=causal_attn,
                time_as_cond=True,
                obs_as_cond=True,
                n_cond_layers=n_cond_layers,
                p_drop_residual=p_drop_residual,
                n_global_cond_tokens=n_global_cond_tokens,
            )
        else:
            raise ValueError(f"Unknown arch: {arch}")

        # EDM preconditioning: wrap base denoiser
        self.noise_schedule_type = noise_schedule_type
        self.edm_schedule = None
        self.edm_use_heun = edm_use_heun
        if noise_schedule_type == 'edm':
            from models.edm import EDMPrecond, EDMNoiseSchedule
            base_denoiser = EDMPrecond(base_denoiser, sigma_data=edm_sigma_data)
            self.edm_schedule = EDMNoiseSchedule(
                sigma_min=edm_sigma_min,
                sigma_max=edm_sigma_max,
                sigma_data=edm_sigma_data,
                p_mean=edm_p_mean,
                p_std=edm_p_std,
                rho=edm_rho,
            )

        # Wrap in CompositionalDenoiser if using primitives
        if n_primitives > 0:
            from models.compositional import (
                PrimitiveEncoder, PerceiverPrimitiveEncoder,
                CompositionalDenoiser)

            assert demo_obs_horizon is not None and demo_obs_horizon > 0, \
                "demo_obs_horizon must be set when using a demo encoder"

            if encoder_type == 'perceiver':
                self.primitive_encoder = PerceiverPrimitiveEncoder(
                    input_dim=obs_feature_dim,
                    n_primitives=n_primitives,
                    latent_dim=latent_dim,
                    n_latent_tokens=n_latent_tokens,
                    d_model=perceiver_d_model,
                    n_heads=perceiver_n_heads,
                    n_layers=perceiver_n_layers,
                    demo_horizon=demo_obs_horizon,
                )
            else:
                self.primitive_encoder = PrimitiveEncoder(
                    input_dim=obs_feature_dim,
                    n_primitives=n_primitives,
                    latent_dim=latent_dim,
                    demo_horizon=demo_obs_horizon,
                    hidden_dim=encoder_hidden_dim,
                    latent_pooling=latent_pooling,
                    segment_demos=segment_demos,
                    separate_encoders=separate_encoders,
                    segment_length=segment_length,
                )
            self.model = CompositionalDenoiser(
                base_denoiser=base_denoiser,
                n_primitives=n_primitives,
                latent_dim=latent_dim,
                arch=arch,
                cond_dim=obs_feature_dim if arch == 'transformer' else None,
                per_primitive_z_proj=per_primitive_z_proj,
                compose_norm=compose_norm,
                slot_dropout=slot_dropout,
            )
        else:
            self.model = base_denoiser

        self._demo_feature_cache = None  # set by build_demo_feature_cache()

        self.normalizer = LinearNormalizer()
        self.noise_scheduler = noise_scheduler
        self.horizon = horizon
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.action_dim = action_dim
        self.obs_feature_dim = obs_feature_dim

        if num_inference_steps is None:
            if noise_scheduler is not None:
                num_inference_steps = noise_scheduler.config.num_train_timesteps
            else:
                num_inference_steps = 18  # EDM default
        self.num_inference_steps = num_inference_steps

        # Timestep importance sampling
        self.timestep_sampling = timestep_sampling
        self.timestep_bias_power = timestep_bias_power
        if timestep_sampling == 'power':
            T = noise_scheduler.config.num_train_timesteps
            alpha = timestep_bias_power
            probs = torch.tensor([(t + 1) ** alpha for t in range(T)],
                                 dtype=torch.float32)
            probs /= probs.sum()
            self.register_buffer('_timestep_probs', probs)
            weights = 1.0 / (T * probs)
            self.register_buffer('_timestep_weights', weights)

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    # ========= compositional helpers ============
    def _encode_demos(self, demo_obs):
        """Encode demo observations into combined latents.

        Args:
            demo_obs: {key: (B, N, demo_T, *shape)} — normalized demo observations
        Returns:
            z: (B, K, L) or (B, N*K, L)
        """
        first = next(iter(demo_obs.values()))
        B, N, demo_T = first.shape[:3]

        # Flatten (B, N, demo_T, ...) → (B*N*demo_T, ...) for vision encoder
        flat_demo = dict_apply(
            demo_obs, lambda x: x.reshape(B * N * demo_T, *x.shape[3:]))
        demo_features = self.obs_encoder(flat_demo)  # (B*N*demo_T, feat_dim)
        demo_features = demo_features.reshape(B, N, demo_T, -1)

        # Pad or truncate to expected demo_horizon
        expected_T = self.primitive_encoder.demo_horizon
        if demo_T < expected_T:
            pad = demo_features[:, :, -1:, :].expand(
                B, N, expected_T - demo_T, -1)
            demo_features = torch.cat([demo_features, pad], dim=2)
        elif demo_T > expected_T:
            demo_features = demo_features[:, :, :expected_T, :]

        # Encode each demo independently
        zs = []
        for n in range(N):
            z_n = self.primitive_encoder(demo_features[:, n])  # (B, K, L)
            zs.append(z_n)

        # Combine latents
        if self.average_latents:
            z = torch.stack(zs, dim=1).mean(dim=1)  # (B, K, L)
        else:
            z = torch.cat(zs, dim=1)  # (B, N*K, L)

        return z

    def encode_demos(self, demo_obs):
        """Public API: encode raw (unnormalized) demo observations.

        Args:
            demo_obs: {key: (B, N, demo_T, *shape)} — raw observations
        Returns:
            z: (B, K, L) or (B, N*K, L)
        """
        assert self.compositional, "encode_demos requires compositional model"
        ndemo_obs = self.normalizer.normalize(demo_obs)
        return self._encode_demos(ndemo_obs)

    @torch.no_grad()
    def build_demo_feature_cache(self, dataset):
        """Pre-encode all episode demo features through the vision encoder.

        Stores a (num_episodes, max_demo_len, feat_dim) tensor on device.
        Call periodically during training to refresh with updated encoder weights.
        """
        import numpy as np

        was_training = self.training
        self.eval()

        num_episodes = len(dataset.episodes)
        demo_T = dataset.max_demo_len
        feat_dim = self.obs_feature_dim
        stride = dataset.encoder_stride
        device = self.device

        cache = torch.zeros(num_episodes, demo_T, feat_dim)

        for ep_idx in range(num_episodes):
            ep_start = int(dataset._episode_starts[ep_idx])
            ep_end = int(dataset._episode_ends[ep_idx])
            eff_T = len(range(0, ep_end - ep_start, stride))

            # Strided low-dim from preloaded arrays
            eef_pos = dataset.all_eef_pos[ep_start:ep_end:stride]
            eef_ori = dataset.all_eef_ori[ep_start:ep_end:stride]
            gripper = dataset.all_gripper_qpos[ep_start:ep_end:stride]

            # Strided images
            if dataset.in_memory:
                agentview = dataset.all_agentview[ep_start:ep_end:stride]
                eye_in_hand = dataset.all_eye_in_hand[ep_start:ep_end:stride]
            else:
                import h5py
                import cv2
                hdf5_path, demo_key, _ = dataset.episodes[ep_idx]
                k_a = dataset._hdf5_keys['agentview_image']
                k_e = dataset._hdf5_keys['eye_in_hand_image']
                with h5py.File(hdf5_path, 'r') as f:
                    demo = f['data'][demo_key]
                    imgs_a = demo['obs'][k_a][::stride]
                    imgs_e = demo['obs'][k_e][::stride]
                sz = dataset.img_size
                agentview = np.stack(
                    [cv2.resize(im, (sz, sz)) for im in imgs_a])
                eye_in_hand = np.stack(
                    [cv2.resize(im, (sz, sz)) for im in imgs_e])

            obs = {
                'agentview_image': torch.from_numpy(
                    agentview.transpose(0, 3, 1, 2)
                    .astype(np.float32) / 255.0),
                'robot0_eye_in_hand_image': torch.from_numpy(
                    eye_in_hand.transpose(0, 3, 1, 2)
                    .astype(np.float32) / 255.0),
                'robot0_eef_pos': torch.from_numpy(
                    eef_pos.astype(np.float32)),
                'robot0_eef_ori': torch.from_numpy(
                    eef_ori.astype(np.float32)),
                'robot0_gripper_qpos': torch.from_numpy(
                    gripper.astype(np.float32)),
            }

            nobs = self.normalizer.normalize(obs)
            nobs_dev = {k: v.to(device) for k, v in nobs.items()}
            features = self.obs_encoder(nobs_dev)  # (eff_T, feat_dim)

            cache[ep_idx, :eff_T] = features.cpu()
            if eff_T < demo_T:
                cache[ep_idx, eff_T:] = cache[ep_idx, eff_T - 1]

        self._demo_feature_cache = cache.to(device)

        if was_training:
            self.train()

    def _encode_demos_cached(self, demo_ep_indices):
        """Encode demos using cached vision features.

        Args:
            demo_ep_indices: (B, N) episode indices
        Returns:
            z: (B, K, L) or (B, N*K, L)
        """
        B, N = demo_ep_indices.shape
        # Gather cached features: (B, N, demo_T, feat_dim)
        features = self._demo_feature_cache[demo_ep_indices.long()]

        # Pad or truncate to expected demo_horizon (cache may differ
        # from model's demo_horizon when fine-tuning on a new dataset)
        expected_T = self.primitive_encoder.demo_horizon
        demo_T = features.shape[2]
        if demo_T < expected_T:
            pad = features[:, :, -1:, :].expand(
                B, N, expected_T - demo_T, -1)
            features = torch.cat([features, pad], dim=2)
        elif demo_T > expected_T:
            features = features[:, :, :expected_T, :]

        # PrimitiveEncoder per demo
        zs = []
        for n in range(N):
            z_n = self.primitive_encoder(features[:, n])  # (B, K, L)
            zs.append(z_n)

        if self.average_latents:
            z = torch.stack(zs, dim=1).mean(dim=1)  # (B, K, L)
        else:
            z = torch.cat(zs, dim=1)  # (B, N*K, L)
        return z

    @torch.no_grad()
    def precompute_all_latents(self, dataset):
        """Compute latents for every episode using the current encoder weights.

        Requires that build_demo_feature_cache() has been called first.

        Returns:
            latents: (num_episodes, K, L) or (num_episodes, K, M, L) tensor
        """
        assert self.compositional, "precompute_all_latents requires compositional model"
        assert self._demo_feature_cache is not None, \
            "Call build_demo_feature_cache() before precompute_all_latents()"

        was_training = self.training
        self.eval()

        num_episodes = len(dataset.episodes)
        all_latents = []
        for ep_idx in range(num_episodes):
            features = self._demo_feature_cache[ep_idx].unsqueeze(0)  # (1, T, F)
            z = self.primitive_encoder(features)  # (1, K, L) or (1, K, M, L)
            all_latents.append(z.squeeze(0))

        latents = torch.stack(all_latents).to(self.device)

        if was_training:
            self.train()

        return latents

    # ========= inference ============
    def conditional_sample(self, condition_data, condition_mask,
                           cond=None, global_cond=None, z=None,
                           generator=None):
        model = self.model

        if self.noise_schedule_type == 'edm':
            from models.edm import edm_sample
            trajectory = edm_sample(
                model=model,
                shape=condition_data.shape,
                noise_schedule=self.edm_schedule,
                num_steps=self.num_inference_steps,
                device=condition_data.device,
                dtype=condition_data.dtype,
                cond=cond,
                global_cond=global_cond,
                z=z,
                arch=self.arch,
                compositional=self.compositional,
                use_heun=self.edm_use_heun,
            )
            trajectory[condition_mask] = condition_data[condition_mask]
            return trajectory

        scheduler = self.noise_scheduler
        trajectory = torch.randn(
            size=condition_data.shape,
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator)

        scheduler.set_timesteps(self.num_inference_steps)

        for t in scheduler.timesteps:
            trajectory[condition_mask] = condition_data[condition_mask]

            if self.compositional:
                if self.arch == 'unet':
                    model_output = model(
                        trajectory, t, z=z, global_cond=global_cond)
                else:
                    model_output = model(
                        trajectory, t, z=z, cond=cond)
            else:
                if self.arch == 'unet':
                    model_output = model(
                        trajectory, t, global_cond=global_cond)
                else:
                    model_output = model(trajectory, t, cond=cond)

            trajectory = scheduler.step(
                model_output, t, trajectory,
                generator=generator).prev_sample

        trajectory[condition_mask] = condition_data[condition_mask]
        return trajectory

    def predict_action(self, obs_dict: Dict[str, torch.Tensor],
                       demo_latents: torch.Tensor = None
                       ) -> Dict[str, torch.Tensor]:
        """
        obs_dict: {key: (B, To, *obs_shape)}
        demo_latents: optional (B, K, L) pre-computed compositional latents
        Returns: {'action': (B, Na, Da), 'action_pred': (B, T, Da)}
        """
        nobs = self.normalizer.normalize(obs_dict)
        value = next(iter(nobs.values()))
        B = value.shape[0]
        To = self.n_obs_steps
        T = self.horizon
        Da = self.action_dim
        device = self.device
        dtype = self.dtype

        # Encode observations: (B, To, ...) -> (B*To, ...) -> encode -> reshape
        this_nobs = dict_apply(
            nobs, lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
        nobs_features = self.obs_encoder(this_nobs)

        cond_data = torch.zeros(
            size=(B, T, Da), device=device, dtype=dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)

        if self.arch == 'unet':
            global_cond = nobs_features.reshape(B, -1)
            nsample = self.conditional_sample(
                cond_data, cond_mask,
                global_cond=global_cond, z=demo_latents)
        else:
            cond = nobs_features.reshape(B, To, -1)
            nsample = self.conditional_sample(
                cond_data, cond_mask,
                cond=cond, z=demo_latents)

        # Unnormalize predictions
        naction_pred = nsample[..., :Da]
        action_pred = self.normalizer['action'].unnormalize(naction_pred)

        # Extract action chunk
        start = To - 1
        end = start + self.n_action_steps
        action = action_pred[:, start:end]

        return {
            'action': action,
            'action_pred': action_pred
        }

    def _sample_timesteps(self, batch_size, device):
        T = self.noise_scheduler.config.num_train_timesteps
        if self.timestep_sampling == 'uniform':
            timesteps = torch.randint(0, T, (batch_size,), device=device).long()
            weights = torch.ones(batch_size, device=device)
        else:
            timesteps = torch.multinomial(
                self._timestep_probs.to(device), batch_size, replacement=True)
            weights = self._timestep_weights[timesteps].to(device)
        return timesteps, weights

    # ========= training ============
    def compute_loss(self, batch):
        """
        batch: {'obs': {key: (B, T, *shape)}, 'action': (B, T, Da),
                'demo_obs': {key: (B, N, demo_T, *shape)} optional,
                'demo_ep_indices': (B, N) optional (used with demo cache)}
        Returns: scalar loss
        """
        nobs = self.normalizer.normalize(batch['obs'])
        nactions = self.normalizer['action'].normalize(batch['action'])
        batch_size = nactions.shape[0]
        To = self.n_obs_steps

        # Encode observations
        this_nobs = dict_apply(
            nobs, lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
        nobs_features = self.obs_encoder(this_nobs)

        # Image feature dropout: zero out image features for random samples,
        # keeping low-dim proprioception intact. Forces denoiser to use latents
        # for task identification when visual context is unavailable.
        if self.training and self.obs_image_dropout > 0:
            drop_mask = (torch.rand(batch_size, device=nobs_features.device)
                         < self.obs_image_dropout)
            # Same mask for all obs steps of a sample: (B,) -> (B*To,)
            drop_expanded = drop_mask.unsqueeze(1).expand(
                -1, To).reshape(-1)
            feat_mask = torch.ones_like(nobs_features)
            feat_mask[drop_expanded, :self._img_feature_dim] = 0.0
            nobs_features = nobs_features * feat_mask

        # Compositional: encode the context demonstrations
        z = None
        if self.compositional:
            if (self._demo_feature_cache is not None
                    and 'demo_ep_indices' in batch):
                z = self._encode_demos_cached(batch['demo_ep_indices'])
            elif 'demo_obs' in batch:
                ndemo_obs = self.normalizer.normalize(batch['demo_obs'])
                z = self._encode_demos(ndemo_obs)

        trajectory = nactions  # (B, T, Da)

        if self.arch == 'unet':
            global_cond = nobs_features.reshape(batch_size, -1)
            cond = None
        else:
            cond = nobs_features.reshape(batch_size, To, -1)
            global_cond = None

        # Sample noise
        noise = torch.randn(trajectory.shape, device=trajectory.device)

        if self.noise_schedule_type == 'edm':
            # EDM training: continuous sigma, preconditioned denoising loss
            sigma = self.edm_schedule.sample_sigmas(batch_size, trajectory.device)
            noisy_trajectory = self.edm_schedule.add_noise(trajectory, noise, sigma)
            loss_weight = self.edm_schedule.loss_weight(sigma)

            # The model (EDMPrecond-wrapped) returns the denoised prediction
            if self.compositional:
                if self.arch == 'unet':
                    pred = self.model(
                        noisy_trajectory, sigma, z=z,
                        global_cond=global_cond)
                else:
                    pred = self.model(
                        noisy_trajectory, sigma, z=z, cond=cond)
            else:
                if self.arch == 'unet':
                    pred = self.model(
                        noisy_trajectory, sigma, global_cond=global_cond)
                else:
                    pred = self.model(noisy_trajectory, sigma, cond=cond)

            target = trajectory  # EDM predicts denoised sample
            per_element_loss = F.mse_loss(pred, target, reduction='none')

            if 'action_mask' in batch:
                mask = batch['action_mask'].unsqueeze(-1)
                per_sample_loss = (per_element_loss * mask).sum(dim=[1, 2]) \
                    / mask.sum(dim=[1, 2]).clamp(min=1)
            else:
                per_sample_loss = per_element_loss.mean(
                    dim=list(range(1, per_element_loss.ndim)))

            loss = (per_sample_loss * loss_weight).mean()

            if self.latent_decorr_weight > 0 and z is not None:
                from models.compositional import latent_decorrelation_loss
                loss = loss + self.latent_decorr_weight * latent_decorrelation_loss(z)

            return loss

        # Standard DDPM/DDIM training
        timesteps, is_weights = self._sample_timesteps(
            batch_size, trajectory.device)

        # Forward diffusion
        noisy_trajectory = self.noise_scheduler.add_noise(
            trajectory, noise, timesteps)

        # Predict noise
        if self.compositional:
            if self.arch == 'unet':
                pred = self.model(
                    noisy_trajectory, timesteps, z=z,
                    global_cond=global_cond)
            else:
                pred = self.model(
                    noisy_trajectory, timesteps, z=z, cond=cond)
        else:
            if self.arch == 'unet':
                pred = self.model(
                    noisy_trajectory, timesteps, global_cond=global_cond)
            else:
                pred = self.model(noisy_trajectory, timesteps, cond=cond)

        # Loss
        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        per_element_loss = F.mse_loss(pred, target, reduction='none')

        # Masked loss for variable-length full-episode training
        if 'action_mask' in batch:
            # action_mask: (B, T) with 1.0 for real, 0.0 for padding
            mask = batch['action_mask'].unsqueeze(-1)  # (B, T, 1)
            # Weight per-element loss by mask, average over action dim,
            # then normalize by actual episode length per sample
            per_sample_loss = (per_element_loss * mask).sum(dim=[1, 2]) \
                / mask.sum(dim=[1, 2]).clamp(min=1)
        else:
            per_sample_loss = per_element_loss.mean(
                dim=list(range(1, per_element_loss.ndim)))

        loss = (per_sample_loss * is_weights).mean()

        if self.latent_decorr_weight > 0 and z is not None:
            from models.compositional import latent_decorrelation_loss
            loss = loss + self.latent_decorr_weight * latent_decorrelation_loss(z)

        return loss

    def get_optimizer(self, learning_rate=1e-4, weight_decay=1e-6,
                      betas=(0.95, 0.999),
                      transformer_weight_decay=1e-3):
        if self.arch == 'transformer':
            # Get base denoiser's optim groups (handles weight decay separation)
            if self.compositional:
                base_denoiser = self.model.base_denoiser
            else:
                base_denoiser = self.model
            # Unwrap EDMPrecond if present
            from models.edm import EDMPrecond
            if isinstance(base_denoiser, EDMPrecond):
                base_denoiser = base_denoiser.model
            optim_groups = base_denoiser.get_optim_groups(
                weight_decay=transformer_weight_decay)

            # Obs encoder
            optim_groups.append({
                "params": list(self.obs_encoder.parameters()),
                "weight_decay": weight_decay
            })
            # Compositional components
            if self.compositional:
                # CompositionalDenoiser's own params (e.g. z_proj)
                comp_params = [p for n, p in self.model.named_parameters()
                               if not n.startswith('base_denoiser.')]
                if comp_params:
                    optim_groups.append({
                        "params": comp_params,
                        "weight_decay": weight_decay
                    })
                # PrimitiveEncoder
                optim_groups.append({
                    "params": list(self.primitive_encoder.parameters()),
                    "weight_decay": weight_decay
                })

            # Filter out frozen params (requires_grad=False) so AdamW
            # doesn't update them via weight decay alone
            filtered_groups = []
            for g in optim_groups:
                live_params = [p for p in g["params"] if p.requires_grad]
                if live_params:
                    new_g = dict(g)
                    new_g["params"] = live_params
                    filtered_groups.append(new_g)
            optim_groups = filtered_groups
            return torch.optim.AdamW(
                optim_groups, lr=learning_rate, betas=betas)
        else:
            return torch.optim.AdamW(
                self.parameters(), lr=learning_rate,
                betas=betas, weight_decay=weight_decay)
