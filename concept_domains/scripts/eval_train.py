"""Evaluate a trained FTL-IGM (language-conditioned) model on the training tasks.

    python scripts/eval_train.py --dataset object_rearrangement --diffusion_loadpath <run> --condition_guidance_w 1.2

<run> is the run directory relative to logs/<dataset>/, e.g. diffusion/defaults_H1_T100/20260101-000000.
COIN models are evaluated with eval_set_encoder.py.
"""
import numpy as np
import torch as th
import os
import os.path as osp
import pickle
import warnings
import sys
warnings.filterwarnings("ignore")

from scripts_utils import Parser
import diffuser.utils as utils
from diffuser.utils.arrays import to_np
from diffuser.datasets import object_rearrangement


def one_step_object_rearrangement(basedir, diffusion, dataset, renderer, dummy_cond, all_cond_features, all_cond_text, condition_guidance_w, device, mode='train', n_samples_plot=8):
    all_samples = []
    for cond_features in all_cond_features:
        samples = diffusion.p_sample_loop(
            shape=(1, dataset.observation_dim),
            cond=th.tensor(cond_features.reshape(1,-1)).to(device),
            dummy_cond=dummy_cond.to(device),
            compose=False
        )
        all_samples.append(dataset.unnormalize(to_np(samples.trajectories)).squeeze())
    # save, render, eval
    eval_dir = os.path.join(basedir, f'eval_{mode}')
    eval_gen_path = os.path.join(eval_dir, f'eval_{mode}_w_{condition_guidance_w}.pkl')
    if not os.path.isdir(os.path.join(eval_dir)): os.makedirs(eval_dir)
    render_path = os.path.join(eval_dir, f'eval_{mode}_w_{condition_guidance_w}.png')        
    with open(eval_gen_path, 'wb') as f: pickle.dump([all_samples, all_cond_text], f)
    renderer.composite(render_path, np.array(all_samples)[:n_samples_plot], np.array(all_cond_text)[:n_samples_plot])
    object_rearrangement.get_train_acc(all_samples, all_cond_text)

if __name__ == "__main__":
    args = Parser().parse_args('plan')
    device = th.device('cpu' if not th.cuda.is_available() else 'cuda')

    # load diffusion model function from disk
    diffusion_experiment = utils.load_diffusion(
        args.loadbase, args.dataset, args.diffusion_loadpath,
        epoch=args.diffusion_epoch, seed=args.seed,
    )
    diffusion = diffusion_experiment.diffusion
    diffusion.model.eval()
    diffusion = diffusion.to(device)
    dataset = diffusion_experiment.dataset
    renderer = diffusion_experiment.renderer    

    # results path
    basedir = osp.join(args.loadbase, args.dataset, args.diffusion_loadpath)

    # sample from the base model, save, render and get accuracy
    diffusion.condition_guidance_w = args.condition_guidance_w
    if args.dataset == 'object_rearrangement':
        with open(f'data/{args.dataset}/eval_train.pkl', 'rb') as input_file: all_gt, all_cond_features, all_cond_text, dummy_cond = pickle.load(input_file)
        one_step_object_rearrangement(basedir, diffusion, dataset, renderer, dummy_cond, all_cond_features, all_cond_text, args.condition_guidance_w, device)
