"""Train COIN (or the FTL-IGM baseline) on object rearrangement.

COIN, object rearrangement (permutation-invariant demonstration-set encoder +
compositional MLP denoiser):
    python scripts/train.py --dataset object_rearrangement --use_set_encoder True
FTL-IGM baseline (T5 language conditioning): omit both flags.

Any key of config/<dataset>.py can be overridden on the command line.
"""
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch

from scripts_utils import Parser
import diffuser.utils as utils
from diffuser.models import (
    PrimitiveEncoder,
    MultiPrimitiveEncoder,
    CompositionalTemporalUnet,
    TemporalUnet,
    GaussianDiffusion,
    DemoSetEncoder,
    CompositionalMLP,
    CompositionalMLPnet,
)
from diffuser.utils import DemoSetSampler, TrainerObjectRearrangementFewShot


def _parse_dim_mults(dim_mults):
    if isinstance(dim_mults, dict) and '_value' in dim_mults:
        dim_mults = dim_mults['_value']
    if isinstance(dim_mults, str):
        cleaned = dim_mults.strip().replace("(", "").replace(")", "")
        parts = [p for p in cleaned.replace(",", " ").split() if p]
        return tuple(int(p) for p in parts)
    if isinstance(dim_mults, (list, tuple)):
        if len(dim_mults) > 0 and all(isinstance(x, str) for x in dim_mults):
            joined = ''.join(dim_mults)
            cleaned = joined.strip().replace("(", "").replace(")", "")
            parts = [p for p in cleaned.replace(",", " ").split() if p]
            return tuple(int(p) for p in parts)
        return tuple(int(x) for x in dim_mults)
    return tuple(dim_mults)


#-----------------------------------------------------------------------------#
#----------------------------------- setup -----------------------------------#
#-----------------------------------------------------------------------------#


if __name__ == "__main__":
    args = Parser().parse_args('diffusion')
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # dataset
    dataset_config = utils.Config(
        args.loader,
        savepath=(args.savepath, 'dataset_config.pkl'),
        horizon=args.horizon,
        use_padding=args.use_padding,
        max_path_length=args.max_path_length,
        dataset_path=args.dataset_path,
        dataset_stats_path=None if not hasattr(args,'dataset_stats_path') else args.dataset_stats_path,
        use_compositional=getattr(args, 'use_compositional', False),
        encode_full_demo=getattr(args, 'encode_full_demo', False),
        random_same_task_demo=getattr(args, 'random_same_task_demo', False),
        reflect_demo_prob=getattr(args, 'reflect_demo_prob', 0.0),
        compose_n_demos=getattr(args, 'compose_n_demos', 1),
        average_latents=getattr(args, 'average_latents', False),
        only_initial_frames=getattr(args, 'only_initial_frames', False),
    )
    render_config = utils.Config(
        args.renderer,
        savepath=(args.savepath, 'render_config.pkl'),
    )
    dataset = dataset_config()
    if getattr(args, 'tiny_overfit', False):
        n_subset = getattr(args, 'tiny_overfit_n', 8)
        dataset.observations = dataset.observations[:n_subset]
        dataset.conditions = dataset.conditions[:n_subset]
        if hasattr(dataset, 'conds_text'):
            dataset.conds_text = dataset.conds_text[:n_subset]
        dataset.n_episodes = len(dataset.observations)
        dataset.path_lengths = [len(obs) for obs in dataset.observations]
        dataset.normalize()
        dataset.indices = dataset.make_indices(dataset.path_lengths, dataset.horizon)
        if getattr(args, 'tiny_overfit_steps', None):
            args.n_train_steps = int(args.tiny_overfit_steps)
            args.n_steps_per_epoch = int(args.tiny_overfit_steps)
    renderer = render_config()
    observation_dim = dataset.observation_dim
    action_dim = dataset.action_dim

    # model & trainer
    if getattr(args, 'use_set_encoder', False):
        set_encoder = DemoSetEncoder(
            obs_dim=observation_dim,
            hidden_dim=getattr(args, 'set_encoder_hidden', 128),
            latent_dim=args.latent_dim,
            n_primitives=args.n_primitives,
        ).to(args.device)
        model = CompositionalMLP(
            obs_dim=observation_dim,
            hidden_dim=getattr(args, 'primitive_head_hidden', 1024),
            latent_dim=args.latent_dim,
            n_primitives=args.n_primitives,
        ).to(args.device)
        diffusion = GaussianDiffusion(
            model,
            horizon=args.horizon,
            observation_dim=observation_dim,
            action_dim=action_dim,
            n_timesteps=args.n_diffusion_steps,
            loss_type=args.loss_type,
            clip_denoised=args.clip_denoised,
            predict_epsilon=args.predict_epsilon,
            action_weight=args.action_weight,
            loss_weights=args.loss_weights,
            loss_discount=args.loss_discount,
            late_timestep_weight=getattr(args, 'late_timestep_weight', 1.0),
            late_timestep_linear_steps=getattr(args, 'late_timestep_linear_steps', 0),
            mid_timestep_weight=getattr(args, 'mid_timestep_weight', 1.0),
            mid_timestep_start=getattr(args, 'mid_timestep_start', None),
            mid_timestep_end=getattr(args, 'mid_timestep_end', None),
        )
        demo_sampler = DemoSetSampler(dataset, device=args.device)
        trainer = TrainerObjectRearrangementFewShot(
            diffusion,
            dataset,
            renderer,
            set_encoder=set_encoder,
            demo_sampler=demo_sampler,
            demos_per_task=getattr(args, 'demos_per_task', 4),
            autoencode_latents=getattr(args, 'autoencode_latents', False),
            autoencode_use_target=getattr(args, 'autoencode_use_target', False),
            average_latents=getattr(args, 'average_latents', False),
            train_batch_size=args.batch_size,
            train_lr=args.learning_rate,
            gradient_accumulate_every=args.gradient_accumulate_every,
            ema_decay=args.ema_decay,
            log_freq=args.log_freq,
            save_freq=args.save_freq,
            label_freq=max(1, int(args.n_train_steps // args.n_saves)),
            save_parallel=args.save_parallel,
            results_folder=args.savepath,
            bucket=args.bucket,
        )
    elif getattr(args, 'use_compositional', False):
        if getattr(args, 'encode_full_demo', False):
            encoder_horizon = args.max_path_length
            encoder_state_dim = dataset.obs_cond_dim
        else:
            encoder_horizon = args.horizon
            encoder_state_dim = observation_dim
        encoder_cls = MultiPrimitiveEncoder if getattr(args, 'use_per_primitive_encoder', False) else PrimitiveEncoder
        primitive_encoder = encoder_cls(
            state_dim=encoder_state_dim,
            horizon=encoder_horizon,
            n_primitives=args.n_primitives,
            latent_dim=args.latent_dim,
            hidden_dim=getattr(args, 'latent_hidden_dim', 256),
            pooling=getattr(args, 'latent_pooling', 'mean'),
            stride=getattr(args, 'encoder_stride', 1),
            encoder_layers=getattr(args, 'encoder_layers', 2),
        )
        if getattr(args, 'use_compositional_mlpnet', False):
            if args.horizon != 1:
                raise ValueError("CompositionalMLPnet requires horizon=1")
            model = CompositionalMLPnet(
                transition_dim=observation_dim + action_dim,
                n_primitives=args.n_primitives,
                latent_dim=args.latent_dim,
                returns_condition=True,
                condition_dropout=getattr(args, 'condition_dropout', 0.0),
                calc_energy=False,
            )
        else:
            dim_mults = _parse_dim_mults(args.dim_mults)
            base_unet = TemporalUnet(
                horizon=args.horizon,
                transition_dim=observation_dim + action_dim,
                cond_dim=args.latent_dim,
                obs_cond_dim=dataset.obs_cond_dim,
                dim_mults=dim_mults,
                attention=args.attention,
                returns_condition=True,
                condition_dropout=getattr(args, 'condition_dropout', 0.0),
                calc_energy=False,
                use_film=getattr(args, 'use_film', False),
                mask_obs_cond=getattr(args, 'mask_obs_cond', None),
            )
            model = CompositionalTemporalUnet(base_unet, n_primitives=args.n_primitives)
        diffusion = GaussianDiffusion(
            model,
            horizon=args.horizon,
            observation_dim=observation_dim,
            action_dim=action_dim,
            n_timesteps=args.n_diffusion_steps,
            loss_type=args.loss_type,
            clip_denoised=args.clip_denoised,
            predict_epsilon=args.predict_epsilon,
            action_weight=args.action_weight,
            loss_weights=args.loss_weights,
            loss_discount=args.loss_discount,
            returns_condition=True,
            condition_guidance_w=args.condition_guidance_w,
            primitive_encoder=primitive_encoder,
            use_encoder_cond=True,
            use_discrete_latents=getattr(args, 'use_discrete_latents', False),
            task_loss_weight=getattr(args, 'task_loss_weight', 0.0),
            latent_corr_weight=getattr(args, 'latent_corr_weight', 0.0),
            latent_adv_weight=getattr(args, 'latent_adv_weight', 0.0),
            latent_adv_hidden_dim=getattr(args, 'latent_adv_hidden_dim', 128),
            latent_adv_update_every=getattr(args, 'latent_adv_update_every', 1),
            latent_dim=args.latent_dim,
            hardcode_latents=getattr(args, 'hardcode_latents', False),
            average_latents=getattr(args, 'average_latents', False),
            late_timestep_weight=getattr(args, 'late_timestep_weight', 1.0),
            late_timestep_linear_steps=getattr(args, 'late_timestep_linear_steps', 0),
            mid_timestep_weight=getattr(args, 'mid_timestep_weight', 1.0),
            mid_timestep_start=getattr(args, 'mid_timestep_start', None),
            mid_timestep_end=getattr(args, 'mid_timestep_end', None),
        )
    else:
        dim_mults = _parse_dim_mults(args.dim_mults)
        model_config = utils.Config(
            args.model,
            savepath=(args.savepath, 'model_config.pkl'),
            horizon=args.horizon,
            transition_dim=observation_dim + action_dim, #output
            cond_dim=dataset.cond_dim,
            obs_cond_dim=dataset.obs_cond_dim, #input
            dim_mults=dim_mults,
            attention=args.attention,
            device=args.device,
        )
        diffusion_config = utils.Config(
            args.diffusion,
            savepath=(args.savepath, 'diffusion_config.pkl'),
            horizon=args.horizon,
            observation_dim=observation_dim,
            action_dim=action_dim,
            n_timesteps=args.n_diffusion_steps,
            loss_type=args.loss_type,
            clip_denoised=args.clip_denoised,
            predict_epsilon=args.predict_epsilon,
            ## loss weighting
            action_weight=args.action_weight,
            loss_weights=args.loss_weights,
            loss_discount=args.loss_discount,
            late_timestep_weight=getattr(args, 'late_timestep_weight', 1.0),
            late_timestep_linear_steps=getattr(args, 'late_timestep_linear_steps', 0),
            mid_timestep_weight=getattr(args, 'mid_timestep_weight', 1.0),
            mid_timestep_start=getattr(args, 'mid_timestep_start', None),
            mid_timestep_end=getattr(args, 'mid_timestep_end', None),
            device=args.device,
        )
        model = model_config()
        diffusion = diffusion_config(model)

    trainer_kwargs = dict(
        train_batch_size=args.batch_size,
        train_lr=args.learning_rate,
        gradient_accumulate_every=args.gradient_accumulate_every,
        ema_decay=args.ema_decay,
        log_freq=args.log_freq,
        sample_freq=args.sample_freq,
        save_freq=args.save_freq,
        label_freq=max(1, int(args.n_train_steps // args.n_saves)),
        save_parallel=args.save_parallel,
        results_folder=args.savepath,
        bucket=args.bucket,
        n_reference=args.n_reference,
    )
    if getattr(args, 'use_set_encoder', False):
        diffusion = diffusion.to(args.device)
        set_encoder = set_encoder.to(args.device)
        trainer = trainer  # already built
        # test forward & backward pass with sampled demos
        utils.report_parameters(model)
        print('Testing forward...', end=' ', flush=True)
        sample = demo_sampler.sample(batch_size=args.batch_size, demos_per_task=getattr(args, 'demos_per_task', 4), return_target=True)
        cond_input = sample.targets.unsqueeze(1).to(args.device) if (getattr(args, 'autoencode_latents', False) and getattr(args, 'autoencode_use_target', False)) else sample.demos.to(args.device)
        cond = set_encoder(
            cond_input,
            autoencode=getattr(args, 'autoencode_latents', False),
            average_latents=getattr(args, 'average_latents', False),
        )
        loss, _ = diffusion.loss(sample.targets.to(args.device), cond)
        loss.backward()
        print('✓')
        trainer.train(n_train_steps=int(args.n_train_steps))
        trainer.save(int(args.n_train_steps))
    else:
        trainer_config = utils.Config(
            args.trainer,
            savepath=(args.savepath, 'trainer_config.pkl'),
            **trainer_kwargs,
        )

        # instantiate
        diffusion = diffusion.to(args.device)
        trainer = trainer_config(diffusion, dataset, renderer)

        # test forward & backward pass
        utils.report_parameters(model)
        print('Testing forward...', end=' ', flush=True)
        batch = utils.batchify(dataset[0])
        loss, _ = diffusion.loss(*batch)
        loss.backward()
        print('✓')

        # main loop
        n_epochs = int(args.n_train_steps // args.n_steps_per_epoch)
        for i in range(n_epochs):
            print(f'Epoch {i} / {n_epochs} | {args.savepath}')
            trainer.train(n_train_steps=args.n_steps_per_epoch)
        trainer.save(int(trainer.step))
