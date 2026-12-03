import os
import copy
import numpy as np
import torch
import random
from random import sample

from .arrays import batch_to_device, to_np, to_device, to_torch
from .timer import Timer
from diffuser.datasets import object_rearrangement
from diffuser.utils.demo_sampling import DemoSetSampler
from diffuser.utils.language import t5_embedding
from diffuser.models.set_encoder import DemoSetEncoder


def cycle(dl):
    while True:
        for data in dl:
            yield data

class EMA():
    '''
        empirical moving average
    '''
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new


class Trainer(object):
    def __init__(
        self,
        diffusion_model,
        dataset,
        renderer,
        ema_decay=0.995,
        train_batch_size=32,
        train_lr=2e-5,
        gradient_accumulate_every=2,
        step_start_ema=2000,
        update_ema_every=10,
        log_freq=100,
        sample_freq=1000,
        save_freq=1000,
        label_freq=100000,
        save_parallel=False,
        results_folder='./results',
        n_reference=8,
        bucket=None,
    ):
        super().__init__()
        self.model = diffusion_model
        self.ema = EMA(ema_decay)
        self.ema_model = copy.deepcopy(self.model)
        self.update_ema_every = update_ema_every
        self.step_start_ema = step_start_ema
        self.log_freq = log_freq
        self.sample_freq = sample_freq
        self.save_freq = save_freq
        self.label_freq = label_freq
        self.save_parallel = save_parallel
        self.batch_size = train_batch_size
        self.gradient_accumulate_every = gradient_accumulate_every
        self.dataset = dataset
        self.dataloader = cycle(torch.utils.data.DataLoader(
            self.dataset, batch_size=train_batch_size, num_workers=1, shuffle=True, pin_memory=True
        ))
        self.dataloader_vis = cycle(torch.utils.data.DataLoader(
            self.dataset, batch_size=1, num_workers=0, shuffle=True, pin_memory=True
        ))
        self.renderer = renderer
        self.predictor_optimizer = None
        self.predictor_update_every = int(getattr(self.model, "latent_adv_update_every", 1) or 1)
        self._predictor_step = 0
        predictor = getattr(self.model, "latent_predictor", None)
        if predictor is not None and self.predictor_update_every > 1:
            predictor_params = list(predictor.parameters())
            predictor_param_ids = {id(p) for p in predictor_params}
            main_params = [p for p in self.model.parameters() if id(p) not in predictor_param_ids]
            self.optimizer = torch.optim.Adam(main_params, lr=train_lr)
            self.predictor_optimizer = torch.optim.Adam(predictor_params, lr=train_lr)
        else:
            self.optimizer = torch.optim.Adam(diffusion_model.parameters(), lr=train_lr)
        self.logdir = results_folder
        self.bucket = bucket
        self.n_reference = n_reference
        self.reset_parameters()
        self.step = 0
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def reset_parameters(self):
        self.ema_model.load_state_dict(self.model.state_dict())

    def step_ema(self):
        if self.step < self.step_start_ema:
            self.reset_parameters()
            return
        self.ema.update_model_average(self.ema_model, self.model)

    def train(self, n_train_steps, invert_model=False):
        losses = []
        timer = Timer()
        for _ in range(n_train_steps):
            for _ in range(self.gradient_accumulate_every):
                if not invert_model:
                    batch = next(self.dataloader)
                    batch = batch_to_device(batch, device=self.device)
                    loss, infos = self.model.loss(*batch)
                else:
                    loss, infos = self.invert_model()
                loss = loss / self.gradient_accumulate_every
                losses.append(round(loss.item(), 4))
                if not invert_model:
                    loss.backward()
                else:
                    loss.backward(retain_graph=True)
            self.optimizer.step()
            self.optimizer.zero_grad()
            if self.predictor_optimizer is not None:
                self._predictor_step += 1
                if self._predictor_step % self.predictor_update_every == 0:
                    self.predictor_optimizer.step()
                    self.predictor_optimizer.zero_grad()
            if self.step % self.update_ema_every == 0 and not invert_model:
                self.step_ema()
            if self.step % self.save_freq == 0:
                label = self.step // self.label_freq * self.label_freq
                self.save(label)
            if self.step % self.log_freq == 0:
                infos_str = ' | '.join([f'{key}: {val:8.4f}' for key, val in infos.items()])
                print(f'{self.step}: {loss:8.4f} | {infos_str} | t: {timer():8.4f}', flush=True)
            if self.step == 0 and self.sample_freq and not invert_model and not getattr(self.model, 'use_encoder_cond', False):
                self.render_reference(self.n_reference)
            allow_encoder_samples = getattr(self, 'allow_encoder_samples', False)
            if self.sample_freq and self.step % self.sample_freq == 0 and not invert_model and (allow_encoder_samples or not getattr(self.model, 'use_encoder_cond', False)):
                self.render_samples()
            self.step += 1
        return losses

    def save(self, epoch):
        '''
            saves model and ema to disk;
            syncs to storage bucket if a bucket is specified
        '''
        data = {
            'step': self.step,
            'model': self.model.state_dict(),
            'ema': self.ema_model.state_dict()
        }
        savepath = os.path.join(self.logdir, f'state_{epoch}.pt')
        torch.save(data, savepath)
        print(f'[ utils/training ] Saved model to {savepath}', flush=True)
        

    def load(self, epoch):
        '''
            loads model and ema from disk
        '''
        loadpath = os.path.join(self.logdir, f'state_{epoch}.pt')
        data = torch.load(loadpath, weights_only=False)

        self.step = data['step']
        self.model.load_state_dict(data['model'])
        self.ema_model.load_state_dict(data['ema'])


    def invert_model(self,):
        '''
            concept inference
        '''
        pass


    def render_reference(self, batch_size=10):
        '''
            render training points
        '''
        if getattr(self.model, 'use_encoder_cond', False):
            return


    def render_samples(self, batch_size=2, n_samples=8):
        '''
            generate and render samples
        '''
        if getattr(self.model, 'use_encoder_cond', False):
            return


#############################################
class TrainerObjectRearrangement(Trainer):
    def __init__(
        self,
        diffusion_model,
        dataset,
        renderer,
        ema_decay=0.995,
        train_batch_size=32,
        train_lr=2e-5,
        gradient_accumulate_every=2,
        step_start_ema=2000,
        update_ema_every=10,
        log_freq=100,
        sample_freq=1000,
        save_freq=1000,
        label_freq=100000,
        save_parallel=False,
        results_folder='./results',
        n_reference=8,
        bucket=None,
    ):
        super().__init__(
            diffusion_model,
            dataset,
            renderer,
            ema_decay=ema_decay,
            train_batch_size=train_batch_size,
            train_lr=train_lr,
            gradient_accumulate_every=gradient_accumulate_every,
            step_start_ema=step_start_ema,
            update_ema_every=update_ema_every,
            log_freq=log_freq,
            sample_freq=sample_freq,
            save_freq=save_freq,
            label_freq=label_freq,
            save_parallel=save_parallel,
            results_folder=results_folder,
            n_reference=n_reference,
            bucket=bucket,
        )

    def invert_model(self, invert_model=True):
        batch_idx = random.randint(0,int(self.dataset.observations.shape[0])-1)
        x, cond, dummy_cond = to_device(self.dataset.observations[batch_idx].reshape(1,-1), self.device), \
                                self.dataset.conditions, \
                                to_device(self.dataset.dummy_cond, self.device)
        loss, infos = self.model.loss(x, cond, dummy_cond, invert_model=invert_model)
        return loss, infos

    def render_reference(self, batch_size=10):
        dataloader_tmp = cycle(torch.utils.data.DataLoader(
            self.dataset, batch_size=batch_size, num_workers=0, shuffle=True, pin_memory=True
        ))
        batch = dataloader_tmp.__next__()
        dataloader_tmp.close()
        trajectories = to_np(batch.trajectories)
        conditions = [object_rearrangement.get_task(cond) for cond in to_np(batch.conditions)]
        normed_observations = trajectories
        observations = self.dataset.unnormalize(normed_observations)
        savepath = os.path.join(self.logdir, f'_sample-reference.png')
        self.renderer.composite(savepath, observations, conditions)

    def render_samples(self, batch_size=2, n_samples=8):
        for i in range(batch_size):
            batch = self.dataloader_vis.__next__()
            shapes = [0,1,2]
            shapes_text = ['circle', 'triangle', 'square']
            cond_shapes = sample(shapes, 2)
            relations = ['right of', 'above']
            cond_relation = sample(relations, 1)[0]
            conditions_text = [shapes_text[cond_shapes[0]] + ' ' + cond_relation + ' ' + shapes_text[cond_shapes[1]]]
            conditions = t5_embedding(conditions_text[0]).to(self.device)
            dummy_cond = to_device(batch.dummy_cond, self.device)
            conditions = conditions.repeat(n_samples,1)
            dummy_cond = dummy_cond.repeat(n_samples,1)
            samples = self.ema_model(conditions, dummy_cond)
            trajectories = to_np(samples.trajectories)
            normed_observations = trajectories
            observations = self.dataset.unnormalize(normed_observations)
            savepath = os.path.join(self.logdir, f'sample-{self.step}-{i}.png')
            self.renderer.composite(savepath, observations, np.array(conditions_text).repeat(n_samples).reshape(n_samples,-1))



class TrainerObjectRearrangementFewShot:
    def __init__(
        self,
        diffusion_model,
        dataset,
        renderer,
        set_encoder: DemoSetEncoder,
        demo_sampler: DemoSetSampler,
        demos_per_task: int = 4,
        autoencode_latents: bool = False,
        autoencode_use_target: bool = False,
        average_latents: bool = False,
        ema_decay=0.995,
        train_batch_size=32,
        train_lr=2e-5,
        gradient_accumulate_every=2,
        step_start_ema=2000,
        update_ema_every=10,
        log_freq=100,
        save_freq=1000,
        label_freq=100000,
        save_parallel=False,
        results_folder='./results',
        bucket=None,
    ):
        self.model = diffusion_model
        self.set_encoder = set_encoder
        self.demo_sampler = demo_sampler
        self.demos_per_task = demos_per_task
        self.autoencode_latents = autoencode_latents
        self.autoencode_use_target = autoencode_use_target
        self.average_latents = average_latents
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ema = EMA(ema_decay)
        self.ema_model = copy.deepcopy(self.model)
        self.update_ema_every = update_ema_every
        self.step_start_ema = step_start_ema
        self.log_freq = log_freq
        self.save_freq = save_freq
        self.label_freq = label_freq
        self.save_parallel = save_parallel
        self.batch_size = train_batch_size
        self.gradient_accumulate_every = gradient_accumulate_every
        self.dataset = dataset
        self.renderer = renderer
        self.model = self.model.to(self.device)
        self.set_encoder = self.set_encoder.to(self.device)
        self.ema_model = copy.deepcopy(self.model)
        self.predictor_optimizer = None
        self.predictor_update_every = int(getattr(self.model, "latent_adv_update_every", 1) or 1)
        self._predictor_step = 0
        predictor = getattr(self.model, "latent_predictor", None)
        if predictor is not None and self.predictor_update_every > 1:
            predictor_params = list(predictor.parameters())
            predictor_param_ids = {id(p) for p in predictor_params}
            main_params = [p for p in diffusion_model.parameters() if id(p) not in predictor_param_ids]
            main_params = main_params + list(set_encoder.parameters())
            self.optimizer = torch.optim.Adam(main_params, lr=train_lr)
            self.predictor_optimizer = torch.optim.Adam(predictor_params, lr=train_lr)
        else:
            self.optimizer = torch.optim.Adam(
                list(diffusion_model.parameters()) + list(set_encoder.parameters()),
                lr=train_lr,
            )
        self.logdir = results_folder
        self.bucket = bucket
        self.n_reference = 0
        self.step = 0
        self.timer = Timer()

    def reset_parameters(self):
        self.ema_model.load_state_dict(self.model.state_dict())

    def step_ema(self):
        if self.step < self.step_start_ema:
            self.reset_parameters()
            return
        self.ema.update_model_average(self.ema_model, self.model)

    def train(self, n_train_steps):
        losses = []
        for _ in range(n_train_steps):
            for _ in range(self.gradient_accumulate_every):
                batch = self.demo_sampler.sample(
                    batch_size=self.batch_size,
                    demos_per_task=self.demos_per_task,
                    return_target=True,
                )
                demos = batch.demos.to(self.device)
                targets = batch.targets.to(self.device)
                cond_input = targets.unsqueeze(1) if (self.autoencode_latents and self.autoencode_use_target) else demos
                cond_z = self.set_encoder(
                    cond_input,
                    autoencode=self.autoencode_latents,
                    average_latents=self.average_latents,
                )
                loss, infos = self.model.loss(targets, cond_z)
                loss = loss / self.gradient_accumulate_every
                losses.append(round(loss.item(), 4))
                loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()
            if self.predictor_optimizer is not None:
                self._predictor_step += 1
                if self._predictor_step % self.predictor_update_every == 0:
                    self.predictor_optimizer.step()
                    self.predictor_optimizer.zero_grad()
            if self.step % self.update_ema_every == 0:
                self.step_ema()
            if self.step % self.save_freq == 0:
                label = self.step // self.label_freq * self.label_freq
                self.save(label)
            if self.step % self.log_freq == 0:
                infos_str = ' | '.join([f'{key}: {val:8.4f}' for key, val in infos.items()]) if infos else ''
                print(f'{self.step}: {loss:8.4f} | {infos_str} | t: {self.timer():8.4f}', flush=True)
            self.step += 1
        return losses

    def save(self, epoch):
        os.makedirs(self.logdir, exist_ok=True)
        data = {
            'step': self.step,
            'model': self.model.state_dict(),
            'ema': self.ema_model.state_dict(),
            'set_encoder': self.set_encoder.state_dict(),
        }
        savepath = os.path.join(self.logdir, f'state_{epoch}.pt')
        torch.save(data, savepath)
        print(f'[ utils/training ] Saved model to {savepath}', flush=True)
