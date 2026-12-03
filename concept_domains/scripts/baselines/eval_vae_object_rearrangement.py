import argparse
import glob
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from baselines.vae import VAE, optimize_latent, load_checkpoint  # noqa: E402
from diffuser.datasets.object_rearrangement import ObjectRearrangement  # noqa: E402
from diffuser.datasets import object_rearrangement  # noqa: E402


def normalize_obs(x, mins, maxs):
    x = np.asarray(x, dtype=np.float32)
    x = (x - mins) / (maxs - mins + 1e-5)
    return x * 2 - 1


def main():
    parser = argparse.ArgumentParser(description="Evaluate VAE baseline on Object Rearrangement.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset_path", default=str(PROJECT_ROOT / "data" / "object_rearrangement" / "training_dataset.pkl"))
    parser.add_argument("--eval_train_path", default=str(PROJECT_ROOT / "data" / "object_rearrangement" / "eval_train.pkl"))
    parser.add_argument("--new_demo_glob", default=str(PROJECT_ROOT / "data" / "object_rearrangement" / "new_demo*.pkl"))
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--latent_steps", type=int, default=500)
    parser.add_argument("--latent_lr", type=float, default=1e-2)
    parser.add_argument("--n_samples", type=int, default=50)
    parser.add_argument("--sample_std", type=float, default=0.1)
    parser.add_argument("--out_dir", default=str(PROJECT_ROOT / "outputs" / "baselines" / "vae_object_eval"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    dataset = ObjectRearrangement(dataset_path=args.dataset_path)
    model = VAE(traj_dim=dataset.observation_dim, init_dim=0, horizon=1, latent_dim=args.latent_dim, hidden_dim=512).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    model.eval()

    # Training eval
    if os.path.exists(args.eval_train_path):
        with open(args.eval_train_path, "rb") as f:
            all_gt, all_cond_features, all_cond_text, _ = pickle.load(f)
        samples = []
        # No init state; use z=0
        z = torch.zeros(1, args.latent_dim, device=device)
        for _ in all_cond_features:
            pred = model.decode(None, z).cpu().numpy().squeeze()
            samples.append(dataset.unnormalize(pred))
        acc = object_rearrangement.get_train_acc(samples, all_cond_text)
        with open(os.path.join(args.out_dir, "eval_train.pkl"), "wb") as f:
            pickle.dump([samples, all_cond_text], f)
        print(f"train_acc: {acc}")

    # New concepts
    for path in sorted(Path(p) for p in glob.glob(args.new_demo_glob)):
        with open(path, "rb") as f:
            demos, cond_text, _ = pickle.load(f)
        demos = [d for d in demos]
        norm_demos = [normalize_obs(d, dataset.mins, dataset.maxs)[None, :] for d in demos]
        init_states = [np.zeros((0,), dtype=np.float32) for _ in demos]
        z_star, _ = optimize_latent(model, norm_demos, init_states, args.latent_steps, args.latent_lr, device=device, seed=0)
        samples = []
        for _ in range(args.n_samples):
            z_noise = z_star + args.sample_std * torch.randn_like(z_star)
            pred = model.decode(None, z_noise).cpu().numpy().squeeze()
            samples.append(dataset.unnormalize(pred))
        object_rearrangement.get_learned_concept_acc(samples, cond_text, str(path))
        out_path = os.path.join(args.out_dir, f"{path.stem}_samples.pkl")
        with open(out_path, "wb") as f:
            pickle.dump([samples, cond_text], f)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
