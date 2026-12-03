"""Shape and gradient checks for the COIN modules (no data needed)."""
import torch

from diffuser.models import (
    CompositionalMLP,
    CompositionalTemporalUnet,
    DemoSetEncoder,
    GaussianDiffusion,
    PrimitiveEncoder,
    TemporalUnet,
)


def test_set_encoder_is_permutation_invariant():
    encoder = DemoSetEncoder(obs_dim=21, hidden_dim=64, latent_dim=16, n_primitives=2)
    demos = torch.randn(3, 4, 21)
    z1 = encoder(demos)
    z2 = encoder(demos[:, torch.randperm(4)])
    assert z1.shape == (3, 2, 16)
    assert torch.allclose(z1, z2, atol=1e-6)


def test_compositional_mlp_sums_per_latent_predictions():
    model = CompositionalMLP(obs_dim=21, hidden_dim=128, latent_dim=16, n_primitives=2)
    x, z, t = torch.randn(5, 21), torch.randn(5, 2, 16), torch.randint(0, 100, (5,))
    eps, parts = model(x, z, t, return_per_primitive=True)
    assert eps.shape == x.shape
    assert torch.allclose(eps, parts[0] + parts[1], atol=1e-5)
    # any number of latents can be composed at inference time
    assert model(x, torch.randn(5, 3, 16), t).shape == x.shape


def test_rearrangement_loss_reaches_encoder_and_denoiser():
    encoder = DemoSetEncoder(obs_dim=21, hidden_dim=64, latent_dim=16, n_primitives=2)
    model = CompositionalMLP(obs_dim=21, hidden_dim=128, latent_dim=16, n_primitives=2)
    diffusion = GaussianDiffusion(model, horizon=1, observation_dim=21, action_dim=0, n_timesteps=10)
    loss, _ = diffusion.loss(torch.rand(4, 21) * 2 - 1, encoder(torch.rand(4, 3, 21) * 2 - 1))
    loss.backward()
    assert all(p.grad is not None for p in encoder.parameters())
    assert sum(p.grad.abs().sum() for p in model.parameters() if p.grad is not None) > 0


def test_compositional_temporal_unet_shapes():
    batch, horizon, obs_dim, demo_len, state_dim = 2, 32, 13, 150, 52
    encoder = PrimitiveEncoder(state_dim=state_dim, horizon=demo_len, n_primitives=2, latent_dim=16,
                               hidden_dim=64, pooling="flat", stride=10, encoder_layers=3)
    z = encoder(torch.randn(batch, demo_len, state_dim))
    assert z.shape == (batch, 2, 16)
    base = TemporalUnet(horizon=horizon, transition_dim=obs_dim, cond_dim=16, obs_cond_dim=state_dim,
                        dim=32, dim_mults=(1, 2), returns_condition=True, condition_dropout=0.0,
                        calc_energy=False)
    unet = CompositionalTemporalUnet(base, n_primitives=2)
    x = torch.randn(batch, horizon, obs_dim)
    eps = unet(x, z, torch.randint(0, 100, (batch,)), dummy_cond=torch.zeros(batch, 16),
               cond_obs=torch.randn(batch, state_dim))
    assert eps.shape == x.shape
