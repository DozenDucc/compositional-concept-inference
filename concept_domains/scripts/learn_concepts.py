"""Learn a new task from a few demonstrations and evaluate it.

FTL-IGM baseline (concept inversion: optimize new T5-space concepts, model frozen):
    python scripts/learn_concepts.py --dataset object_rearrangement --diffusion_loadpath <run> \
        --n_concepts 2 --dataset_name data/object_rearrangement/compos_demo0.pkl
"""
import os
import sys
import os.path as osp
import pickle
import numpy as np
import copy
import torch as th
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import random
import warnings
warnings.filterwarnings("ignore")

from scripts_utils import Parser
import diffuser.utils as utils
from diffuser.utils.arrays import to_np, to_device
from diffuser.datasets import object_rearrangement


def learn_concept(args, diffusion, trainer, dataset, demos, device, dummy_cond=None):
    if not osp.isdir(trainer.logdir): os.makedirs(trainer.logdir)
    # disable model gradients
    diffusion.model.requires_grad_(False)
    trainer.model.requires_grad_(False)
    trainer.model.model.requires_grad_(False)
    trainer.ema_model.requires_grad_(False)
    trainer.ema_model.model.requires_grad_(False)
    diffusion.eval()
    diffusion.model.eval()
    trainer.model.eval()
    trainer.model.model.eval()
    trainer.ema_model.eval()
    trainer.ema_model.model.eval()
    original_weights = []
    for w in trainer.model.model.state_dict().items(): original_weights.append(w[1].detach().clone())
    # init concepts: Gaussian and allow input update 
    init_cond_features = np.random.normal(0, 1, args.n_concepts*dataset.cond_dim).astype(np.float32)
    cond_features = th.nn.Parameter(th.tensor(copy.deepcopy(init_cond_features.reshape(args.n_concepts,-1)), device=device, requires_grad=True))
    if args.learn_weights:
        init_weights = np.random.uniform(0, 1, args.n_concepts).astype(np.float32) #weights: uniform  
        cond_weights = th.nn.Parameter(th.tensor(copy.deepcopy(init_weights), device=device, requires_grad=True))
    else:
        cond_weights = args.condition_guidance_w
    diffusion.condition_guidance_w = cond_weights
    # replace the training data by the new task's demonstrations
    trainer.dataset.observations = demos
    if hasattr(trainer.dataset,'horizon'):
        trainer.dataset.path_lengths = [len(obs) for obs in trainer.dataset.observations]
    trainer.dataset.normalize()
    trainer.dataset.observations = th.from_numpy(trainer.dataset.observations).to(th.float32)
    if hasattr(trainer.dataset, 'horizon') and hasattr(trainer.dataset, 'normed_observations'):
        trainer.dataset.normed_observations = to_device(th.from_numpy(trainer.dataset.normed_observations).to(th.float32), device)
        if hasattr(trainer.dataset, 'make_indices'):
            trainer.dataset.indices = trainer.dataset.make_indices(trainer.dataset.path_lengths, trainer.dataset.horizon)
    if dummy_cond is not None:
        trainer.dataset.dummy_cond = dummy_cond.to(th.float32)
    else:
        trainer.dataset.dummy_cond = th.tensor(trainer.dataset.dummy_cond.reshape(1,-1)).to(device)
    trainer.dataset.conditions = cond_features
    # optimization
    trainer.model.condition_guidance_w = cond_weights
    if args.learn_weights:
        trainer.optimizer = th.optim.Adam([trainer.dataset.conditions, trainer.model.condition_guidance_w], lr=args.learning_rate)
    else:
        trainer.optimizer = th.optim.Adam([trainer.dataset.conditions], lr=args.learning_rate)
    # training concept representation (same as diffusion training but derive loss by inputs)
    for i in range(args.n_epochs):
        print(f'Epoch {i} / {args.n_epochs} | {trainer.logdir}')
        losses = trainer.train(n_train_steps=args.n_steps_per_epoch, invert_model=True)
    plt.figure()
    plt.plot(list(range(len(losses))),losses)
    plt.savefig(osp.join(trainer.logdir, f'learn_concept_training_loss.png'))
    plt.close()
    # confirm only inputs changed not model weights
    curr_weights = trainer.model.model.state_dict()
    for w_orig, w_curr in zip(original_weights, curr_weights.items()): assert (w_orig == w_curr[1]).all()
    if args.learn_weights:
        assert th.equal(diffusion.condition_guidance_w, trainer.model.condition_guidance_w) and th.equal(trainer.model.condition_guidance_w, cond_weights)
    else:
        assert diffusion.condition_guidance_w == trainer.model.condition_guidance_w == cond_weights
    # save learned concept representations
    with open(osp.join(trainer.logdir, f'learned_concept.pkl'), 'wb') as f: pickle.dump([trainer.dataset.conditions, trainer.model.condition_guidance_w], f) 
    return trainer.dataset.conditions, trainer.model.condition_guidance_w 

def one_step_object_rearrangement(basedir, diffusion, dataset, renderer, dummy_cond, conditions, cond_text, weight_str, dataset_name, n_samples=50, n_samples_plot=8):
    all_samples = []
    for _ in range(n_samples):
        samples = diffusion.p_sample_loop(
            shape=(1, dataset.observation_dim),
            cond=conditions,
            dummy_cond=dummy_cond,
            compose=True 
        )
        all_samples.append(dataset.unnormalize(to_np(samples.trajectories)).squeeze())
    # save, render, eval
    savepath = osp.join(basedir, f'gen_concept_{weight_str}.pkl')
    with open(savepath, 'wb') as f: pickle.dump([all_samples, cond_text], f)    
    renderpath = osp.join(basedir, f'gen_concept_{weight_str}.png')
    renderer.composite(renderpath, np.array(all_samples)[:n_samples_plot], np.repeat(cond_text, n_samples_plot))
    object_rearrangement.get_learned_concept_acc(all_samples, cond_text, dataset_name)

def one_step_object_rearrangement_compos(basedir, compose_dataset, diffusion, dataset, renderer, dummy_cond, conditions, weights, cond_text, learn_weights, weight_str, device, n_samples=50, n_samples_plot=2):
    #load train concepts cond
    with open(compose_dataset, 'rb') as input_file: compos_cond_features, compos_cond_text = pickle.load(input_file)
    # generate composition with train concepts 
    for i, (seen_cond_feat, seen_cond_text) in enumerate(zip(compos_cond_features, compos_cond_text)):  
        all_samples = []
        if learn_weights:
            diffusion.condition_guidance_w = th.nn.Parameter(th.tensor([float(w) for w in weights]+[1.0]).to(device),requires_grad=False)
        for _ in range(n_samples):
            samples = diffusion.p_sample_loop(
                shape=(1, dataset.observation_dim),
                cond=th.cat([conditions, th.tensor(seen_cond_feat).to(device)], axis=0),                
                dummy_cond=dummy_cond,
                compose=True
            )
            all_samples.append(dataset.unnormalize(to_np(samples.trajectories)).squeeze())
        # save, render, eval
        savepath = osp.join(basedir, f'eval_concept_compos{i}_{weight_str}.pkl')
        with open(savepath, 'wb') as f: pickle.dump([all_samples, cond_text, seen_cond_text], f)        
        renderpath = osp.join(basedir, f'eval_concept_compos{i}_{weight_str}.png')
        renderer.composite(renderpath, np.array(all_samples)[:n_samples_plot], np.repeat(seen_cond_text,n_samples_plot))
        object_rearrangement.get_compos_learned_acc(all_samples, cond_text, seen_cond_text)

if __name__ == "__main__":
    args = Parser().parse_args('plan')
    device = th.device('cpu' if not th.cuda.is_available() else 'cuda')  

    # load diffusion model function from disk
    diffusion_experiment = utils.load_diffusion(
        args.loadbase, args.dataset, args.diffusion_loadpath,
        epoch=args.diffusion_epoch, seed=args.seed,
    )
    diffusion = diffusion_experiment.diffusion
    renderer = diffusion_experiment.renderer
    dataset = diffusion_experiment.dataset
    trainer = diffusion_experiment.trainer
    basedir = osp.join(args.loadbase, args.dataset, args.diffusion_loadpath)
    
    # load new task demos
    with open(args.dataset_name, 'rb') as input_file: shapes, cond_text, dummy_cond = pickle.load(input_file)
    demos = np.array(shapes).reshape(len(shapes),-1)
    new_concept_name = args.dataset_name.split("/")[-1][:-4]

    # set paths
    weight_str = '' if args.learn_weights else f'w_{args.condition_guidance_w}'
    trainer.logdir = osp.join(basedir, f'{new_concept_name}', f'n_cond_{args.n_concepts}', f'{weight_str}')

    # learn new concept
    conditions, weights = learn_concept(args, diffusion, trainer, dataset, demos, device, dummy_cond)
    if args.learn_weights:
        weight_str = 'w'
        for cond_idx in range(args.n_concepts): weight_str += f'_{str(round(float(diffusion.condition_guidance_w[cond_idx]),2))}'

    # evaluate learned concept
    one_step_object_rearrangement(trainer.logdir, diffusion, dataset, renderer, dummy_cond, conditions, cond_text, weight_str, args.dataset_name)
    if args.compose_dataset is not None: # compose the new concept with a known concept
        one_step_object_rearrangement_compos(trainer.logdir, args.compose_dataset, diffusion, dataset, renderer, dummy_cond, conditions, weights, cond_text, args.learn_weights, weight_str, device)
