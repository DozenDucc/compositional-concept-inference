"""Checks that need data/object_rearrangement/training_dataset.pkl (skipped otherwise)."""
from diffuser.models import CompositionalMLP, DemoSetEncoder, GaussianDiffusion
from diffuser.utils import DemoSetSampler
from diffuser.utils.training import TrainerObjectRearrangementFewShot


def test_sampler_groups_demos_by_relation(rearrangement_dataset):
    sampler = DemoSetSampler(rearrangement_dataset)
    batch = sampler.sample(batch_size=4, demos_per_task=3, return_target=True)
    assert batch.demos.shape == (4, 3, rearrangement_dataset.observation_dim)
    assert batch.targets.shape == (4, rearrangement_dataset.observation_dim)
    for concept_id, demo_idxs, target_idx in zip(batch.concept_ids, batch.demo_indices, batch.target_indices):
        for idx in list(demo_idxs) + [target_idx]:
            assert sampler._task_id_from_cond(rearrangement_dataset.conditions[idx]) == concept_id.item()


def test_short_training_run_saves_checkpoint(rearrangement_dataset, tmp_path):
    obs_dim = rearrangement_dataset.observation_dim
    encoder = DemoSetEncoder(obs_dim=obs_dim, hidden_dim=64, latent_dim=16, n_primitives=2)
    model = CompositionalMLP(obs_dim=obs_dim, latent_dim=16, n_primitives=2, hidden_dim=128)
    diffusion = GaussianDiffusion(model, horizon=1, observation_dim=obs_dim, action_dim=0, n_timesteps=10)
    trainer = TrainerObjectRearrangementFewShot(
        diffusion, rearrangement_dataset, None, set_encoder=encoder,
        demo_sampler=DemoSetSampler(rearrangement_dataset), demos_per_task=2,
        train_batch_size=2, train_lr=1e-3, gradient_accumulate_every=1,
        log_freq=5, save_freq=5, label_freq=5, results_folder=str(tmp_path),
    )
    trainer.train(n_train_steps=6)
    assert list(tmp_path.glob("state_*.pt"))
