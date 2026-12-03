import os
import torch
import torch.nn as nn
import torch.nn.functional as F


def _as_tensor(x, device):
    if torch.is_tensor(x):
        return x.to(device)
    return torch.as_tensor(x, device=device)


class VAE(nn.Module):
    def __init__(self, traj_dim, init_dim, horizon, latent_dim=32, hidden_dim=512):
        super().__init__()
        self.traj_dim = traj_dim
        self.init_dim = init_dim
        self.horizon = horizon
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        enc_in = traj_dim * horizon
        self.encoder = nn.Sequential(
            nn.Linear(enc_in, hidden_dim),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)

        dec_in = init_dim + latent_dim
        self.decoder = nn.Sequential(
            nn.Linear(dec_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, traj_dim * horizon),
        )

    def encode(self, traj):
        if traj.ndim == 2:
            traj = traj.unsqueeze(0)
        bsz = traj.shape[0]
        x = traj.reshape(bsz, -1)
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, init_state, z):
        if init_state is None or self.init_dim == 0:
            init_t = torch.zeros(z.shape[0], 0, device=z.device, dtype=z.dtype)
        else:
            init_t = init_state
            if init_t.ndim == 1:
                init_t = init_t.unsqueeze(0)
        if z.ndim == 1:
            z = z.unsqueeze(0)
        x = torch.cat([init_t, z], dim=-1)
        out = self.decoder(x)
        out = out.view(-1, self.horizon, self.traj_dim)
        return out

    def forward(self, traj, init_state):
        mu, logvar = self.encode(traj)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(init_state, z)
        return recon, mu, logvar


def loss_fn(recon, traj, mu, logvar):
    recon_loss = F.mse_loss(recon, traj)
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl, recon_loss, kl


def train(model, dataloader, optimizer, device, steps, log_every=100, grad_clip=None):
    model.train()
    losses = []
    step = 0
    data_iter = iter(dataloader)
    while step < steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)
        traj = _as_tensor(batch.trajectories, device)
        init_state = _as_tensor(batch.conditions_obs, device)
        if traj.ndim == 2:
            traj = traj.unsqueeze(0)
        if init_state.ndim == 1:
            init_state = init_state.unsqueeze(0)
        recon, mu, logvar = model(traj, init_state)
        loss, recon_loss, kl = loss_fn(recon, traj, mu, logvar)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        losses.append(loss.item())
        if log_every and (step + 1) % log_every == 0:
            avg = sum(losses[-log_every:]) / min(len(losses), log_every)
            print(f"step {step + 1}: loss {avg:.6f} (recon {recon_loss.item():.6f}, kl {kl.item():.6f})")
        step += 1
    return losses


def optimize_latent(model, demos, init_states, steps, lr, device, seed=0):
    """
    Optimize a single z for a set of demos (decoder fixed).
    demos: list of tensors/arrays (H, traj_dim) normalized
    init_states: list of tensors/arrays (init_dim,) normalized
    """
    torch.manual_seed(seed)
    z = nn.Parameter(torch.randn(1, model.latent_dim, device=device))
    opt = torch.optim.Adam([z], lr=lr)
    for _ in range(steps):
        total = 0.0
        for demo, init in zip(demos, init_states):
            demo_t = _as_tensor(demo, device)
            init_t = _as_tensor(init, device)
            if demo_t.ndim == 2:
                demo_t = demo_t.unsqueeze(0)
            if init_t.ndim == 1:
                init_t = init_t.unsqueeze(0)
            recon = model.decode(init_t, z)
            total = total + F.mse_loss(recon, demo_t)
        total = total / max(1, len(demos))
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
    return z.detach(), float(total.item())


def sample(model, init_state, z, noise_std=0.0, device="cpu"):
    init_t = _as_tensor(init_state, device)
    z_t = _as_tensor(z, device)
    if noise_std > 0:
        z_t = z_t + noise_std * torch.randn_like(z_t)
    with torch.no_grad():
        return model.decode(init_t, z_t)


def save_checkpoint(path, model, optimizer=None, step=None, meta=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "step": step,
        "meta": meta or {},
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, path)


def load_checkpoint(path, model, optimizer=None, map_location=None):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt
