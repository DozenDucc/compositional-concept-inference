from diffuser.utils import watch

#------------------------ base ------------------------#

## automatically make experiment names for planning
## by labelling folders with these args

args_to_watch = [
    ('prefix', ''),
    ('horizon', 'H'),
    ('n_diffusion_steps', 'T'),
]

logbase = 'logs'

base = {
    'diffusion': {
        'horizon': 1,
        'n_diffusion_steps': 100,
        'action_weight': 10,
        'loss_weights': None,
        'loss_discount': 1,
        # Optional diffusion timestep weighting
        'late_timestep_weight': 1.0,
        'late_timestep_linear_steps': 0,
        'predict_epsilon': True, 
        'dim_mults': (1, 2, 4, 8),
        'returns_condition': True,
        'condition_guidance_w': 1., 
        'attention': False,
        'renderer': 'utils.ObjectRearrangementRenderer', 

        ## dataset
        'dataset': 'object_rearrangement',
        'loader': 'datasets.ObjectRearrangement',
        'clip_denoised': True,
        'use_padding': True,
        'max_path_length': 1000,
        'dataset_path': "data/object_rearrangement/training_dataset.pkl",

        ## COIN: demonstration encoder + compositional denoiser
        ## (--use_set_encoder True for COIN on this domain)
        'use_set_encoder': False,
        'use_compositional': False,
        'use_compositional_mlpnet': False,
        'encode_full_demo': False,
        'compose_n_demos': 1,
        'random_same_task_demo': False,
        'demos_per_task': 4,
        'n_primitives': 2,
        'latent_dim': 32,
        'set_encoder_hidden': 128,
        'primitive_head_hidden': 1024,
        'latent_hidden_dim': 256,
        'latent_pooling': 'mean',
        'encoder_stride': 1,
        'encoder_layers': 2,
        'use_per_primitive_encoder': False,
        'use_film': False,
        'mask_obs_cond': None,
        'use_discrete_latents': False,
        'task_loss_weight': 0.0,
        'hardcode_latents': False,
        'latent_corr_weight': 0.0,
        'latent_adv_weight': 0.0,
        'latent_adv_hidden_dim': 128,
        'latent_adv_update_every': 1,
        'autoencode_latents': False,
        'autoencode_use_target': False,
        'average_latents': False,

        ## serialization
        'logbase': logbase,
        'prefix': 'diffusion/defaults',
        'exp_name': watch(args_to_watch),

        ## training
        'trainer': 'utils.TrainerObjectRearrangement',
        'n_steps_per_epoch': 10000,
        'loss_type': 'l2',
        'n_train_steps': 200e3, #number of training steps
        'batch_size': 32,
        'learning_rate': 2e-4,
        'gradient_accumulate_every': 2,
        'log_freq': 100,
        'ema_decay': 0.995,
        'save_freq': 20000,
        'sample_freq': 20000,
        'n_saves': 5,
        'save_parallel': False,
        'n_reference': 8,
        'bucket': None,
        'device': 'cuda',
        'seed': None,
    },

}
