import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _as_tensor(x, device):
    if torch.is_tensor(x):
        return x.to(device)
    return torch.as_tensor(x, device=device)


class BCMLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


def optimize_condition_bc(model, demos, init_states, cond_dim, steps, lr, device, seed=0):
    """
    Optimize a single condition vector c for a set of demos.
    demos: list of tensors/arrays (H, 13) normalized
    init_states: list of tensors/arrays (52,) normalized
    Returns c (1, cond_dim) and final loss.
    """
    torch.manual_seed(seed)
    c = nn.Parameter(torch.randn(1, cond_dim, device=device))
    opt = torch.optim.Adam([c], lr=lr)
    for _ in range(steps):
        total = 0.0
        for demo, init in zip(demos, init_states):
            demo_t = _as_tensor(demo, device)
            init_t = _as_tensor(init, device)
            if demo_t.ndim == 2:
                s_t = demo_t[:-1]
                s_tp1 = demo_t[1:]
            else:
                raise ValueError("demo must be (H,13)")
            if init_t.ndim == 1:
                init_t = init_t.unsqueeze(0)
            init_rep = init_t.expand(s_t.shape[0], init_t.shape[-1])
            c_rep = c.expand(s_t.shape[0], cond_dim)
            inp = torch.cat([s_t, init_rep, c_rep], dim=-1)
            pred = model(inp)
            total = total + F.mse_loss(pred, s_tp1)
        total = total / max(1, len(demos))
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
    return c.detach(), float(total.item())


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
