import os
import pickle
import glob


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
