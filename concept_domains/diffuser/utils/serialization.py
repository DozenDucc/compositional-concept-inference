import os
import pickle
import glob
import ast

from collections import namedtuple

DiffusionExperiment = namedtuple('Diffusion', 'dataset renderer model diffusion ema trainer epoch')

def mkdir(savepath):
    """
        returns `True` iff `savepath` is created
    """
    if not os.path.exists(savepath):
        os.makedirs(savepath)
        return True
    else:
        return False

def get_latest_epoch(loadpath):
    states = glob.glob1(os.path.join(*loadpath), 'state_*')
    latest_epoch = -1
    for state in states:
        epoch = int(state.replace('state_', '').replace('.pt', ''))
        latest_epoch = max(epoch, latest_epoch)
    return latest_epoch

def load_config(*loadpath):
    loadpath = os.path.join(*loadpath)
    config = pickle.load(open(loadpath, 'rb'))
    print(f'[ utils/serialization ] Loaded config from {loadpath}')
    print(config)
    return config

def load_set_encoder_checkpoint(checkpoint, obs_dim, device='cpu', returns_condition=False):
    """Rebuild a COIN object-rearrangement model from a checkpoint written by train.py
    with --use_set_encoder True (keys 'set_encoder', 'model', 'ema').

    The number of latents K, latent size L and hidden widths are read from the parameter
    shapes, so no config is needed. The denoiser gets the EMA weights and the encoder its
    trained weights (the trainer keeps no EMA copy of the encoder).
    Returns (set_encoder, diffusion, K, L).
    """
    import torch
    from diffuser.models import CompositionalMLP, DemoSetEncoder, GaussianDiffusion

    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    enc_sd, ema_sd = state['set_encoder'], state['ema']
    enc_hidden = enc_sd['demo_mlp.0.weight'].shape[0]
    latent_dim = ema_sd['model.affine.0.weight'].shape[1]
    n_latents = enc_sd['head.2.weight'].shape[0] // latent_dim
    hidden = ema_sd['model.backbone.0.weight'].shape[0]
    time_dim = ema_sd['model.time_mlp.1.weight'].shape[1]
    n_timesteps = ema_sd['betas'].shape[0]

    set_encoder = DemoSetEncoder(obs_dim=obs_dim, hidden_dim=enc_hidden, latent_dim=latent_dim,
                                 n_primitives=n_latents)
    model = CompositionalMLP(obs_dim=obs_dim, time_dim=time_dim, hidden_dim=hidden,
                             latent_dim=latent_dim, n_primitives=n_latents)
    diffusion = GaussianDiffusion(model, horizon=1, observation_dim=obs_dim, action_dim=0,
                                  n_timesteps=n_timesteps, loss_type='l2', clip_denoised=True,
                                  predict_epsilon=True, returns_condition=returns_condition)
    set_encoder.load_state_dict(enc_sd)
    diffusion.load_state_dict(ema_sd)
    set_encoder.to(device).eval()
    diffusion.to(device).eval()
    return set_encoder, diffusion, n_latents, latent_dim


def load_diffusion(*loadpath, epoch='latest', device='cuda:0', seed=None, load_dataset=True):
    dataset_config = load_config(*loadpath, 'dataset_config.pkl')
    render_config = load_config(*loadpath, 'render_config.pkl')
    model_config_path = os.path.join(*loadpath, 'model_config.pkl')
    diffusion_config_path = os.path.join(*loadpath, 'diffusion_config.pkl')
    trainer_config = load_config(*loadpath, 'trainer_config.pkl')
    trainer_config._dict['results_folder'] = os.path.join(*loadpath)

    renderer = render_config()
    if os.path.exists(model_config_path) and os.path.exists(diffusion_config_path):
        model_config = load_config(*loadpath, 'model_config.pkl')
        diffusion_config = load_config(*loadpath, 'diffusion_config.pkl')
        model = model_config()
        diffusion = diffusion_config(model)
    else:
        args_path = os.path.join(*loadpath, 'args.json')
        if not os.path.exists(args_path):
            raise FileNotFoundError(f'No model_config.pkl or args.json found in {os.path.join(*loadpath)}')
        import json
        with open(args_path, 'r') as f:
            train_args = json.load(f)

        def _parse(val, default=None):
            if val is None:
                return default
            if isinstance(val, dict) and '_value' in val:
                val = val.get('_value', default)
            if isinstance(val, str):
                try:
                    return ast.literal_eval(val)
                except Exception:
                    return val
            return val

        # Lazy imports to avoid heavyweight imports unless needed.
        from diffuser.models import (
            TemporalUnet,
            CompositionalTemporalUnet,
            GaussianDiffusion,
            PrimitiveEncoder,
        )
        dataset = dataset_config() if load_dataset else None
        observation_dim = dataset.observation_dim if dataset is not None else int(train_args.get('observation_dim', 0))
        action_dim = dataset.action_dim if dataset is not None else int(train_args.get('action_dim', 0))
        horizon = int(train_args.get('horizon', 1))
        dim_mults = tuple(_parse(train_args.get('dim_mults', (1, 2, 4, 8)), (1, 2, 4, 8)))
        attention = bool(_parse(train_args.get('attention', False), False))
        condition_dropout = float(train_args.get('condition_dropout', 0.0))
        use_film = bool(_parse(train_args.get('use_film', False), False))
        mask_obs_cond = _parse(train_args.get('mask_obs_cond', None), None)
        returns_condition = bool(_parse(train_args.get('returns_condition', True), True))
        condition_guidance_w = _parse(train_args.get('condition_guidance_w', 1.0), 1.0)
        loss_type = train_args.get('loss_type', 'l2')
        clip_denoised = bool(_parse(train_args.get('clip_denoised', True), True))
        predict_epsilon = bool(_parse(train_args.get('predict_epsilon', True), True))
        action_weight = float(train_args.get('action_weight', 1.0))
        loss_weights = _parse(train_args.get('loss_weights', None), None)
        loss_discount = float(train_args.get('loss_discount', 1.0))
        late_timestep_weight = float(train_args.get('late_timestep_weight', 1.0))
        late_timestep_linear_steps = int(train_args.get('late_timestep_linear_steps', 0))
        mid_timestep_weight = float(train_args.get('mid_timestep_weight', 1.0))
        mid_timestep_start = _parse(train_args.get('mid_timestep_start', None), None)
        mid_timestep_end = _parse(train_args.get('mid_timestep_end', None), None)
        n_timesteps = int(train_args.get('n_diffusion_steps', 100))

        use_compositional = bool(train_args.get('use_compositional', False))
        if use_compositional:
            latent_dim = int(train_args.get('latent_dim', 128))
            n_primitives = int(train_args.get('n_primitives', 2))
            base_unet = TemporalUnet(
                horizon=horizon,
                transition_dim=observation_dim + action_dim,
                cond_dim=latent_dim,
                obs_cond_dim=dataset.obs_cond_dim if dataset is not None else int(train_args.get('obs_cond_dim', 0)),
                dim_mults=dim_mults,
                attention=attention,
                returns_condition=True,
                condition_dropout=condition_dropout,
                calc_energy=False,
                use_film=use_film,
                mask_obs_cond=mask_obs_cond,
            )
            encode_full_demo = bool(train_args.get('encode_full_demo', False))
            if encode_full_demo:
                encoder_horizon = int(train_args.get('max_path_length', horizon))
                encoder_state_dim = dataset.obs_cond_dim if dataset is not None else int(train_args.get('obs_cond_dim', 0))
            else:
                encoder_horizon = horizon
                encoder_state_dim = observation_dim
            primitive_encoder = PrimitiveEncoder(
                state_dim=encoder_state_dim,
                horizon=encoder_horizon,
                n_primitives=n_primitives,
                latent_dim=latent_dim,
                hidden_dim=int(train_args.get('latent_hidden_dim', 256)),
                pooling=str(train_args.get('latent_pooling', 'mean')),
                stride=int(train_args.get('encoder_stride', 1)),
                encoder_layers=int(train_args.get('encoder_layers', 2)),
            )
            model = CompositionalTemporalUnet(base_unet, n_primitives=n_primitives)
            diffusion = GaussianDiffusion(
                model,
                horizon=horizon,
                observation_dim=observation_dim,
                action_dim=action_dim,
                n_timesteps=n_timesteps,
                loss_type=loss_type,
                clip_denoised=clip_denoised,
                predict_epsilon=predict_epsilon,
                action_weight=action_weight,
                loss_weights=loss_weights,
                loss_discount=loss_discount,
                returns_condition=returns_condition,
                condition_guidance_w=condition_guidance_w,
                primitive_encoder=primitive_encoder,
                use_encoder_cond=True,
                use_discrete_latents=bool(train_args.get('use_discrete_latents', False)),
                task_loss_weight=float(train_args.get('task_loss_weight', 0.0)),
                latent_dim=latent_dim,
                hardcode_latents=bool(train_args.get('hardcode_latents', False)),
                average_latents=bool(train_args.get('average_latents', False)),
                late_timestep_weight=late_timestep_weight,
                late_timestep_linear_steps=late_timestep_linear_steps,
                mid_timestep_weight=mid_timestep_weight,
                mid_timestep_start=mid_timestep_start,
                mid_timestep_end=mid_timestep_end,
            )
        else:
            model = TemporalUnet(
                horizon=horizon,
                transition_dim=observation_dim + action_dim,
                cond_dim=dataset.cond_dim if dataset is not None else int(train_args.get('cond_dim', 0)),
                obs_cond_dim=dataset.obs_cond_dim if dataset is not None else int(train_args.get('obs_cond_dim', 0)),
                dim_mults=dim_mults,
                attention=attention,
                returns_condition=returns_condition,
                condition_dropout=condition_dropout,
                calc_energy=False,
                use_film=use_film,
                mask_obs_cond=mask_obs_cond,
            )
            diffusion = GaussianDiffusion(
                model,
                horizon=horizon,
                observation_dim=observation_dim,
                action_dim=action_dim,
                n_timesteps=n_timesteps,
                loss_type=loss_type,
                clip_denoised=clip_denoised,
                predict_epsilon=predict_epsilon,
                action_weight=action_weight,
                loss_weights=loss_weights,
                loss_discount=loss_discount,
                returns_condition=returns_condition,
                condition_guidance_w=condition_guidance_w,
                late_timestep_weight=late_timestep_weight,
                late_timestep_linear_steps=late_timestep_linear_steps,
                mid_timestep_weight=mid_timestep_weight,
                mid_timestep_start=mid_timestep_start,
                mid_timestep_end=mid_timestep_end,
            )

    if load_dataset:
        dataset = dataset_config()
        trainer = trainer_config(diffusion, dataset, renderer)

        if epoch == 'latest':
            epoch = get_latest_epoch(loadpath)

        print(f'\n[ utils/serialization ] Loading model epoch: {epoch}\n')

        trainer.load(epoch)   
        ema = trainer.ema_model
    else:
        dataset = None
        trainer = None
        ema = None

    return DiffusionExperiment(dataset, renderer, model, diffusion, ema, trainer, epoch)

def check_compatibility(experiment_1, experiment_2):
    '''
        returns True if `experiment_1 and `experiment_2` have
        the same normalizers and number of diffusion steps
    '''
    normalizers_1 = experiment_1.dataset.normalizer.get_field_normalizers()
    normalizers_2 = experiment_2.dataset.normalizer.get_field_normalizers()
    for key in normalizers_1:
        norm_1 = type(normalizers_1[key])
        norm_2 = type(normalizers_2[key])
        assert norm_1 == norm_2, \
            f'Normalizers should be identical, found {norm_1} and {norm_2} for field {key}'

    n_steps_1 = experiment_1.diffusion.n_timesteps
    n_steps_2 = experiment_2.diffusion.n_timesteps
    assert n_steps_1 == n_steps_2, \
        ('Number of timesteps should match between diffusion experiments, '
        f'found {n_steps_1} and {n_steps_2}')
