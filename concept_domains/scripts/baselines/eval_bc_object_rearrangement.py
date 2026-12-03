import argparse
import glob
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from baselines.bc import BCMLP, load_checkpoint  # noqa: E402
from diffuser.datasets.object_rearrangement import ObjectRearrangement  # noqa: E402
from diffuser.datasets import object_rearrangement  # noqa: E402


def optimize_condition_object(model, demos, cond_dim, steps, lr, device, seed=0):
    torch.manual_seed(seed)
    c = torch.nn.Parameter(torch.randn(1, cond_dim, device=device))
    opt = torch.optim.Adam([c], lr=lr)
    demos_t = torch.tensor(np.stack(demos, axis=0), device=device)
    for _ in range(steps):
        pred = model(c).expand_as(demos_t)
        loss = F.mse_loss(pred, demos_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return c.detach(), float(loss.item())


def normalize_obs(x, mins, maxs):
    x = np.asarray(x, dtype=np.float32)
    x = (x - mins) / (maxs - mins + 1e-5)
    return x * 2 - 1


def main():
    parser = argparse.ArgumentParser(description="Evaluate BC baseline on Object Rearrangement.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset_path", default=str(PROJECT_ROOT / "data" / "object_rearrangement" / "training_dataset.pkl"))
    parser.add_argument("--eval_train_path", default=str(PROJECT_ROOT / "data" / "object_rearrangement" / "eval_train.pkl"))
    parser.add_argument("--new_demo_glob", default=str(PROJECT_ROOT / "data" / "object_rearrangement" / "new_demo*.pkl"))
    parser.add_argument("--compos_demo_glob", default=str(PROJECT_ROOT / "data" / "object_rearrangement" / "compos_demo*.pkl"))
    parser.add_argument("--compose_dataset", default=str(PROJECT_ROOT / "data" / "object_rearrangement" / "eval_compos_learned_train.pkl"))
    parser.add_argument("--cond_steps", type=int, default=500)
    parser.add_argument("--cond_lr", type=float, default=1e-2)
    parser.add_argument("--n_samples", type=int, default=50)
    parser.add_argument("--out_dir", default=str(PROJECT_ROOT / "outputs" / "baselines" / "bc_object_eval"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    dataset = ObjectRearrangement(dataset_path=args.dataset_path)
    model = BCMLP(input_dim=dataset.cond_dim, output_dim=dataset.observation_dim, hidden_dim=512).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    model.eval()

    # Training eval
    if os.path.exists(args.eval_train_path):
        with open(args.eval_train_path, "rb") as f:
            all_gt, all_cond_features, all_cond_text, _ = pickle.load(f)
        samples = []
        for cond_feat in all_cond_features:
            pred = model(torch.tensor(cond_feat, device=device)).cpu().numpy().squeeze()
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
        norm_demos = [normalize_obs(d, dataset.mins, dataset.maxs) for d in demos]
        c_star, _ = optimize_condition_object(model, norm_demos, dataset.cond_dim, args.cond_steps, args.cond_lr, device)
        samples = []
        for _ in range(args.n_samples):
            pred = model(c_star).cpu().numpy().squeeze()
            samples.append(dataset.unnormalize(pred))
        object_rearrangement.get_learned_concept_acc(samples, cond_text, str(path))
        out_path = os.path.join(args.out_dir, f"{path.stem}_samples.pkl")
        with open(out_path, "wb") as f:
            pickle.dump([samples, cond_text], f)
        print(f"Saved {out_path}")

    # Compositional evaluation
    if os.path.exists(args.compose_dataset):
        with open(args.compose_dataset, "rb") as f:
            compos_cond_features, compos_cond_text = pickle.load(f)
        for path in sorted(Path(p) for p in glob.glob(args.compos_demo_glob)):
            with open(path, "rb") as f:
                demos, cond_text, _ = pickle.load(f)
            demos = [d for d in demos]
            norm_demos = [normalize_obs(d, dataset.mins, dataset.maxs) for d in demos]
            c_star, _ = optimize_condition_object(model, norm_demos, dataset.cond_dim, args.cond_steps, args.cond_lr, device)
            for seen_feat, seen_text in zip(compos_cond_features, compos_cond_text):
                c_comp = c_star + torch.tensor(seen_feat, device=device)
                samples = []
                for _ in range(args.n_samples):
                    pred = model(c_comp).cpu().numpy().squeeze()
                    samples.append(dataset.unnormalize(pred))
                object_rearrangement.get_compos_learned_acc(samples, cond_text, seen_text)
    

if __name__ == "__main__":
    main()
