"""Evaluate a COIN object-rearrangement model (demonstration-set encoder + compositional MLP).

Training relations, held-out compositions, and novel concepts:
    python scripts/eval_set_encoder.py --checkpoint <run>/state_200000.pt --eval_all_training
    python scripts/eval_set_encoder.py --checkpoint <run>/state_200000.pt --eval_all_compos
    python scripts/eval_set_encoder.py --checkpoint <run>/state_200000.pt --eval_all_new

The model hyperparameters are read from <run>/args.json, written by train.py.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import random

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from diffuser.datasets.object_rearrangement import ObjectRearrangement  # noqa: E402
from diffuser.models import (  # noqa: E402
    CompositionalMLPnet,
    CompositionalTemporalUnet,
    TemporalUnet,
    MultiPrimitiveEncoder,
    PrimitiveEncoder,
    GaussianDiffusion,
)
from diffuser.utils import DemoSetSampler  # noqa: E402
from diffuser.utils.arrays import to_np  # noqa: E402
from diffuser.datasets import object_rearrangement  # noqa: E402
from diffuser.utils.serialization import load_config, load_set_encoder_checkpoint  # noqa: E402
from relation_tasks import relation_holds  # noqa: E402


def _dim_mults(value):
    if isinstance(value, dict) and "_value" in value:
        value = value["_value"]
    return tuple(int(v) for v in value)


def _default_args_json(checkpoint: Path) -> Path:
    return checkpoint.parent / "args.json"


def load_args(args_json: Path):
    if args_json is None or not args_json.exists():
        return {}
    with open(args_json, "r") as f:
        return json.load(f)


def load_demos_from_pkl(path: Path):
    import pickle

    with open(path, "rb") as f:
        data = pickle.load(f)
    demos = np.array(data[0])
    cond_text = data[1] if len(data) > 1 and isinstance(data[1], str) else None
    return demos, cond_text


def _normalize_obs(arr: np.ndarray, dataset: ObjectRearrangement):
    """
    Normalize raw observations to [-1, 1] using dataset mins/maxs,
    matching training-time preprocessing.
    """
    arr = np.asarray(arr, dtype=np.float32)
    return ((arr - dataset.mins) / (dataset.maxs - dataset.mins + 1e-5)) * 2 - 1


def _expand_demo_tensor(demo: torch.Tensor, horizon: int):
    if horizon is None or horizon <= 1:
        return demo.unsqueeze(1)
    return demo.unsqueeze(1).repeat(1, horizon, 1)


def _encode_demos_with_primitive_encoder(demos: torch.Tensor, primitive_encoder: PrimitiveEncoder, average_latents: bool):
    """
    Encode demos with a PrimitiveEncoder and optionally average latents per head.

    demos: [B, M, D]
    returns z: [B, K, L] (avg) or [B, K*M, L] (concat)
    """
    if demos.dim() != 3:
        raise ValueError(f"Expected demos [B,M,D], got {demos.shape}")
    horizon = getattr(primitive_encoder, "horizon", 1)
    zs = []
    for j in range(demos.shape[1]):
        demo_j = demos[:, j, :]
        demo_seq = _expand_demo_tensor(demo_j, horizon)
        z_j = primitive_encoder(demo_seq)
        zs.append(z_j)
    if len(zs) == 1 or average_latents:
        z_stack = torch.stack(zs, dim=1)  # [B, M, K, L]
        return z_stack.mean(dim=1)
    return torch.cat(zs, dim=1)


def _encode_demos_per_demo(demos: torch.Tensor, primitive_encoder: PrimitiveEncoder):
    """
    Encode each demo separately and return per-demo latents.

    demos: [B, M, D] -> [B, M, K, L]
    """
    if demos.dim() != 3:
        raise ValueError(f"Expected demos [B,M,D], got {demos.shape}")
    horizon = getattr(primitive_encoder, "horizon", 1)
    zs = []
    for j in range(demos.shape[1]):
        demo_j = demos[:, j, :]
        demo_seq = _expand_demo_tensor(demo_j, horizon)
        z_j = primitive_encoder(demo_seq)
        zs.append(z_j)
    return torch.stack(zs, dim=1)


def _sum_demo_sample_fn(diffusion, x, cond, t, dummy_cond=None, cond_obs=None, cond_im=None, compose=False):
    """
    Sum per-demo predicted noises and use that for the diffusion step.
    cond is expected to be [B, M, K, L] for CompositionalMLPnet.
    """
    if cond is None or cond.dim() != 4:
        raise ValueError(f"Expected cond [B,M,K,L], got {None if cond is None else cond.shape}")
    b, m, k, l = cond.shape
    eps_sum = None
    for j in range(m):
        cond_j = cond[:, j, :, :]
        if isinstance(diffusion.model, CompositionalMLPnet):
            cond_flat = cond_j.reshape(b, -1)
            if dummy_cond is None or dummy_cond.shape[-1] != cond_flat.shape[-1]:
                dummy_j = torch.zeros_like(cond_flat)
            else:
                dummy_j = dummy_cond
            eps_uncond = diffusion.model(x, cond_flat, t, dummy_j, cond_obs, cond_im, force_dropout=True)
            eps_cond = diffusion.model(x, cond_flat, t, dummy_j, cond_obs, cond_im, use_dropout=False)
            eps_j = eps_uncond + diffusion.condition_guidance_w * (eps_cond - eps_uncond)
        else:
            eps_j = diffusion.model(x, cond_j, t, dummy_cond, cond_obs, cond_im, use_dropout=False)
        eps_sum = eps_j if eps_sum is None else eps_sum + eps_j

    t = t.detach().to(torch.int64)
    if diffusion.predict_epsilon:
        x_recon = diffusion.predict_start_from_noise(x, t=t, noise=eps_sum)
    else:
        x_recon = eps_sum
    if diffusion.clip_denoised:
        x_recon.clamp_(-1.0, 1.0)
    model_mean, posterior_variance, posterior_log_variance = diffusion.q_posterior(
        x_start=x_recon, x_t=x, t=t
    )
    model_std = torch.exp(0.5 * posterior_log_variance)
    noise = torch.randn_like(x)
    noise[t == 0] = 0
    values = torch.zeros(len(x), device=x.device)
    return model_mean + model_std * noise, values


def _sanitize_text(name: str) -> str:
    return name.replace("\n", " ").replace("  ", " ").replace("/", "_").strip().replace(" ", "_")


def load_compose_texts(path: Path):
    import pickle

    with open(path, "rb") as f:
        data = pickle.load(f)
    # Expected baseline format: [cond_features, cond_texts]
    if isinstance(data, (list, tuple)) and len(data) >= 2 and isinstance(data[1], (list, tuple)):
        return list(data[1])
    if isinstance(data, (list, tuple)) and all(isinstance(x, str) for x in data):
        return list(data)
    raise ValueError(f"Unrecognized compose_dataset format in {path}")


TRAIN_PREDICATE = "strict"


def evaluate_success(all_samples, cond_texts, dataset_name, is_training):
    if is_training:
        # Ensure we pass a list of strings, one per sample.
        if isinstance(cond_texts, str):
            cond_list = [cond_texts] * len(all_samples)
        elif isinstance(cond_texts, (list, tuple)):
            if len(cond_texts) == len(all_samples):
                cond_list = list(cond_texts)
            elif len(cond_texts) == 1:
                cond_list = cond_texts * len(all_samples)
            else:
                cond_list = [cond_texts[0]] * len(all_samples)
        else:
            cond_list = [''] * len(all_samples)
        if TRAIN_PREDICATE == "relaxed":
            succ = [int(relation_holds(s, c)) for s, c in zip(all_samples, cond_list)]
            print(f'training acc (relaxed predicate) {np.mean(succ)}')
            return succ
        return object_rearrangement.get_train_acc(all_samples, cond_list)

    # For novel/compos concepts, cond_texts should be a single string.
    if isinstance(cond_texts, (list, tuple)):
        if len(cond_texts) == 1:
            cond_texts = cond_texts[0]
        elif len(cond_texts) > 1 and all(ct == cond_texts[0] for ct in cond_texts):
            cond_texts = cond_texts[0]
    return object_rearrangement.get_learned_concept_acc(all_samples, cond_texts, dataset_name)


def main():
    parser = argparse.ArgumentParser(description="Few-shot eval for set-encoder conditioned diffusion.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint with model+set_encoder states.")
    parser.add_argument("--args_json", type=str, default=None, help="Optional path to args.json (defaults to alongside checkpoint).")
    parser.add_argument("--dataset_path", type=str, default="./data/object_rearrangement/training_dataset.pkl",
                        help="Training set the model was trained on (defines the state normalization).")
    parser.add_argument("--demos_path", type=str, default=None, help="Path to a demo pkl (e.g., data/object_rearrangement/compos_demo0.pkl).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train_predicate", choices=["strict", "relaxed"], default="strict",
                        help="Predicate for training relations: the strict training-time check "
                             "(object_rearrangement.get_train_acc) or the relaxed evaluation check "
                             "used for compositions.")
    parser.add_argument("--concept_id", type=int, default=None, help="Training concept id (0-11) for sanity eval.")
    parser.add_argument("--demos_per_task", type=int, default=None, help="Override demos per task.")
    parser.add_argument("--n_samples", type=int, default=64)
    parser.add_argument("--use_swap_diagnostic", action="store_true", help="Also evaluate with primitive order swapped.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save_vis", action="store_true", help="Save composite visualization like baseline eval.")
    parser.add_argument("--results_dir", type=str, default=None, help="Optional override for eval output dir.")
    parser.add_argument("--autoencode_latents", action="store_true", help="Encode a single demo (autoencoder-style) instead of mean pooling.")
    parser.add_argument("--autoencode_same_demo", action="store_true", help="When autoencoding, use the evaluation target demo as encoder input.")
    parser.add_argument("--average_latents", action="store_true", help="Encode each demo to latents and average them (instead of averaging embeddings).")
    parser.add_argument("--sum_demo_eps", action="store_true", help="(MLPnet only) Sum per-demo predicted noises instead of averaging latents.")
    parser.add_argument("--eval_all_training", action="store_true", help="Evaluate all training concepts (loop over all labels).")
    parser.add_argument("--eval_all_compos", action="store_true", help="Evaluate all compositional demo pkls in --compos_dir.")
    parser.add_argument("--compos_dir", type=str, default="./data/object_rearrangement", help="Directory containing compos_demo*.pkl")
    parser.add_argument("--eval_all_new", action="store_true", help="Evaluate all new_demo*.pkl in --new_dir.")
    parser.add_argument("--new_dir", type=str, default="./data/object_rearrangement", help="Directory containing new_demo*.pkl")
    parser.add_argument("--eval_new_train_compose", action="store_true", help="Compose new demos with training concepts from --compose_dataset.")
    parser.add_argument("--compose_dataset", type=str, default="./data/object_rearrangement/eval_compos_learned_train.pkl", help="Training concept list for new+train composition.")
    args = parser.parse_args()
    global TRAIN_PREDICATE
    TRAIN_PREDICATE = args.train_predicate
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ckpt_path = Path(args.checkpoint)
    args_json_path = Path(args.args_json) if args.args_json else _default_args_json(ckpt_path)
    saved_args = load_args(args_json_path)

    latent_dim = saved_args.get("latent_dim", 16)
    n_primitives = saved_args.get("n_primitives", 2)
    n_diffusion_steps = int(saved_args.get("n_diffusion_steps", 100))
    loss_type = saved_args.get("loss_type", "l2")
    clip_denoised = saved_args.get("clip_denoised", True)
    predict_epsilon = saved_args.get("predict_epsilon", True)
    action_weight = saved_args.get("action_weight", 10)
    loss_discount = saved_args.get("loss_discount", 1)
    demos_per_task = args.demos_per_task or saved_args.get("demos_per_task", 4)
    use_set_encoder = bool(saved_args.get("use_set_encoder", False))
    use_compositional = bool(saved_args.get("use_compositional", False))
    use_compositional_mlpnet = bool(saved_args.get("use_compositional_mlpnet", False))

    dataset = ObjectRearrangement(dataset_path=args.dataset_path)
    obs_dim = dataset.observation_dim

    set_encoder = None
    primitive_encoder = None
    state = torch.load(ckpt_path, map_location=args.device, weights_only=False)
    if use_set_encoder or "set_encoder" in state:
        set_encoder, diffusion, n_primitives, latent_dim = load_set_encoder_checkpoint(
            ckpt_path, obs_dim, device=args.device)
    elif use_compositional:
        encoder_horizon = int(saved_args.get("horizon", 1))
        encoder_state_dim = obs_dim
        use_per_primitive_encoder = bool(saved_args.get("use_per_primitive_encoder", False))
        encoder_cls = MultiPrimitiveEncoder if use_per_primitive_encoder else PrimitiveEncoder
        primitive_encoder = encoder_cls(
            state_dim=encoder_state_dim,
            horizon=encoder_horizon,
            n_primitives=n_primitives,
            latent_dim=latent_dim,
            hidden_dim=saved_args.get("latent_hidden_dim", 256),
            pooling=saved_args.get("latent_pooling", "mean"),
            stride=saved_args.get("encoder_stride", 1),
            encoder_layers=saved_args.get("encoder_layers", 2),
        ).to(args.device)
        if use_compositional_mlpnet:
            model = CompositionalMLPnet(
                transition_dim=obs_dim,
                n_primitives=n_primitives,
                latent_dim=latent_dim,
                returns_condition=saved_args.get("returns_condition", True),
                condition_dropout=saved_args.get("condition_dropout", 0.0),
                calc_energy=False,
            ).to(args.device)
        else:
            base_unet = TemporalUnet(
                horizon=1,
                transition_dim=obs_dim,
                cond_dim=latent_dim,
                obs_cond_dim=dataset.obs_cond_dim,
                dim_mults=_dim_mults(saved_args.get("dim_mults", (1, 2, 4, 8))),
                attention=saved_args.get("attention", False),
                returns_condition=saved_args.get("returns_condition", True),
                condition_dropout=saved_args.get("condition_dropout", 0.0),
                calc_energy=False,
                use_film=saved_args.get("use_film", False),
                mask_obs_cond=saved_args.get("mask_obs_cond", None),
            ).to(args.device)
            model = CompositionalTemporalUnet(base_unet, n_primitives=n_primitives).to(args.device)
        diffusion = GaussianDiffusion(
            model,
            horizon=1,
            observation_dim=obs_dim,
            action_dim=0,
            n_timesteps=n_diffusion_steps,
            loss_type=loss_type,
            clip_denoised=clip_denoised,
            predict_epsilon=predict_epsilon,
            action_weight=action_weight,
            loss_discount=loss_discount,
            returns_condition=saved_args.get("returns_condition", True),
            condition_guidance_w=saved_args.get("condition_guidance_w", 1.0),
            primitive_encoder=primitive_encoder,
            use_encoder_cond=True,
            task_loss_weight=saved_args.get("task_loss_weight", 0.0),
            latent_corr_weight=saved_args.get("latent_corr_weight", 0.0),
            latent_adv_weight=saved_args.get("latent_adv_weight", 0.0),
            latent_adv_hidden_dim=saved_args.get("latent_adv_hidden_dim", 128),
            latent_dim=latent_dim,
            hardcode_latents=saved_args.get("hardcode_latents", False),
            average_latents=saved_args.get("average_latents", False),
            use_discrete_latents=saved_args.get("use_discrete_latents", False),
            late_timestep_weight=saved_args.get("late_timestep_weight", 1.0),
            late_timestep_linear_steps=saved_args.get("late_timestep_linear_steps", 0),
            mid_timestep_weight=saved_args.get("mid_timestep_weight", 1.0),
            mid_timestep_start=saved_args.get("mid_timestep_start", None),
            mid_timestep_end=saved_args.get("mid_timestep_end", None),
        ).to(args.device)
    else:
        raise ValueError("Checkpoint args indicate neither use_set_encoder nor use_compositional.")

    if set_encoder is None:
        diffusion.load_state_dict(state["ema"] if "ema" in state else state["model"])

    def _sample_from_demos(demos: torch.Tensor):
        if set_encoder is not None:
            cond_z_local = set_encoder(
                demos,
                autoencode=args.autoencode_latents,
                average_latents=args.average_latents,
            )
        else:
            avg_latents = args.average_latents or saved_args.get("average_latents", False)
            cond_z_local = _encode_demos_with_primitive_encoder(demos, diffusion.primitive_encoder, avg_latents)
            if getattr(diffusion, "use_discrete_latents", False):
                cond_z_local = diffusion.discretize_latents(cond_z_local)
        if isinstance(diffusion.model, CompositionalMLPnet):
            dummy_dim = n_primitives * latent_dim
            dummy_cond_local = torch.zeros(cond_z_local.shape[0], dummy_dim, device=args.device)
        else:
            dummy_cond_local = torch.zeros(cond_z_local.shape[0], cond_z_local.shape[-1], device=args.device)

        if args.sum_demo_eps and isinstance(diffusion.model, CompositionalMLPnet):
            if set_encoder is not None:
                raise ValueError("sum_demo_eps is only supported for PrimitiveEncoder-based MLPnet models.")
            cond_z_per_demo = _encode_demos_per_demo(demos, diffusion.primitive_encoder)
            if getattr(diffusion, "use_discrete_latents", False):
                cond_z_per_demo = diffusion.discretize_latents(cond_z_per_demo)
            cond_for_sampling = cond_z_per_demo.repeat(args.n_samples, 1, 1, 1)
            samples_local = diffusion.p_sample_loop(
                shape=(args.n_samples, obs_dim),
                cond=cond_for_sampling,
                dummy_cond=dummy_cond_local.repeat(args.n_samples, 1),
                verbose=False,
                sample_fn=_sum_demo_sample_fn,
            )
        else:
            samples_local = diffusion.p_sample_loop(
                shape=(args.n_samples, obs_dim),
                cond=cond_z_local.repeat(args.n_samples, 1, 1),
                dummy_cond=dummy_cond_local.repeat(args.n_samples, 1),
                verbose=False,
            )
        traj_local = to_np(samples_local.trajectories)
        all_samples_local = dataset.unnormalize(traj_local)
        return all_samples_local, cond_z_local, dummy_cond_local

    def _eval_single(demos: torch.Tensor, cond_texts, dataset_name: str, is_training: bool):
        all_samples_local, cond_z_local, dummy_cond_local = _sample_from_demos(demos)
        cond_texts_eval = cond_texts if is_training else (cond_texts * len(all_samples_local) if isinstance(cond_texts, list) else cond_texts)
        evaluate_success(all_samples_local, cond_texts_eval, dataset_name, is_training)
        return all_samples_local, cond_texts_eval, cond_z_local, dummy_cond_local

    if args.eval_all_training:
        sampler = DemoSetSampler(dataset, device=args.device)
        print("[eval_set_encoder] Evaluating all training concepts...")
        for concept_id, cond_text in enumerate(sampler._COND_TEXTS):
            pool = sampler._label_to_indices[concept_id]
            chosen = (pool * (demos_per_task // len(pool) + 1))[:demos_per_task]
            demos_norm = dataset.observations[chosen]  # dataset.observations are already normalized
            demos = torch.tensor(demos_norm, device=args.device, dtype=torch.float32).unsqueeze(0)
            all_samples_local, cond_texts_eval, _, _ = _eval_single(demos, [cond_text], f"train_concept_{concept_id}", True)
            if args.save_vis:
                render_config = load_config(ckpt_path.parent, "render_config.pkl")
                renderer = render_config()
                n_plot = min(8, len(all_samples_local))
                renderer.composite(
                    str(Path(args.results_dir or ckpt_path.parent) / f"eval_vis_train_concept_{concept_id}_{args.n_samples}.png"),
                    np.array(all_samples_local)[:n_plot],
                    np.array(cond_texts_eval)[:n_plot],
                )
        return

    if args.eval_all_compos:
        compos_dir = Path(args.compos_dir)
        pkls = sorted(compos_dir.glob("compos_demo*.pkl"))
        if not pkls:
            raise FileNotFoundError(f"No compos_demo*.pkl found in {compos_dir}")
        print(f"[eval_set_encoder] Evaluating all compos pkls in {compos_dir} ...")
        for pkl in pkls:
            demos_np, cond_text = load_demos_from_pkl(pkl)
            demos_norm = _normalize_obs(demos_np, dataset)
            demos = torch.tensor(demos_norm, device=args.device, dtype=torch.float32).unsqueeze(0)
            all_samples_local, cond_texts_eval, _, _ = _eval_single(demos, [cond_text or 'unknown'], pkl.name, False)
            if args.save_vis:
                render_config = load_config(ckpt_path.parent, "render_config.pkl")
                renderer = render_config()
                n_plot = min(8, len(all_samples_local))
                renderer.composite(
                    str(Path(args.results_dir or ckpt_path.parent) / f"eval_vis_{pkl.stem}_{args.n_samples}.png"),
                    np.array(all_samples_local)[:n_plot],
                    np.array(cond_texts_eval)[:n_plot],
                )
        return

    if args.eval_all_new:
        new_dir = Path(args.new_dir)
        pkls = sorted(new_dir.glob("new_demo*.pkl"))
        if not pkls:
            raise FileNotFoundError(f"No new_demo*.pkl found in {new_dir}")
        print(f"[eval_set_encoder] Evaluating all new pkls in {new_dir} ...")
        for pkl in pkls:
            demos_np, cond_text = load_demos_from_pkl(pkl)
            demos_norm = _normalize_obs(demos_np, dataset)
            demos = torch.tensor(demos_norm, device=args.device, dtype=torch.float32).unsqueeze(0)
            all_samples_local, cond_texts_eval, _, _ = _eval_single(demos, [cond_text or 'unknown'], pkl.name, False)
            if args.save_vis:
                render_config = load_config(ckpt_path.parent, "render_config.pkl")
                renderer = render_config()
                n_plot = min(8, len(all_samples_local))
                renderer.composite(
                    str(Path(args.results_dir or ckpt_path.parent) / f"eval_vis_{pkl.stem}_{args.n_samples}.png"),
                    np.array(all_samples_local)[:n_plot],
                    np.array(cond_texts_eval)[:n_plot],
                )
        return

    if args.eval_new_train_compose:
        sampler = DemoSetSampler(dataset, device=args.device)
        compose_texts = load_compose_texts(Path(args.compose_dataset))
        if args.demos_path:
            new_paths = [Path(args.demos_path)]
        else:
            new_dir = Path(args.new_dir)
            new_paths = sorted(new_dir.glob("new_demo*.pkl"))
        if not new_paths:
            raise FileNotFoundError("No new demos found for eval_new_train_compose.")
        print("[eval_set_encoder] Evaluating new + training composition...")
        for new_pkl in new_paths:
            demos_new_np, cond_text_new = load_demos_from_pkl(new_pkl)
            if not cond_text_new or ('above' not in cond_text_new and 'diag:' not in cond_text_new):
                print(
                    f"[eval_set_encoder] Skipping {new_pkl.name}: "
                    f"new+train composition expects a diagonal concept (cond_text='{cond_text_new}')."
                )
                continue
            demos_new_norm = _normalize_obs(demos_new_np, dataset)
            demos_new = torch.tensor(demos_new_norm, device=args.device, dtype=torch.float32).unsqueeze(0)
            for seen_text in compose_texts:
                if seen_text not in sampler._COND_TEXTS:
                    continue
                concept_id = sampler._COND_TEXTS.index(seen_text)
                pool = sampler._label_to_indices[concept_id]
                chosen = random.choices(pool, k=demos_per_task)
                demos_train_norm = dataset.observations[chosen]  # already normalized
                demos_train = torch.tensor(demos_train_norm, device=args.device, dtype=torch.float32).unsqueeze(0)
                demos_combined = torch.cat([demos_new, demos_train], dim=1)
                all_samples_local, _, _ = _sample_from_demos(demos_combined)
                object_rearrangement.get_compos_learned_acc(all_samples_local, cond_text_new, seen_text)
                if args.save_vis:
                    render_config = load_config(ckpt_path.parent, "render_config.pkl")
                    renderer = render_config()
                    n_plot = min(8, len(all_samples_local))
                    vis_name = f"eval_vis_{new_pkl.stem}_plus_{_sanitize_text(seen_text)}_{args.n_samples}.png"
                    renderer.composite(
                        str(Path(args.results_dir or ckpt_path.parent) / vis_name),
                        np.array(all_samples_local)[:n_plot],
                        np.array([seen_text] * n_plot),
                    )
        return

    # Default single evaluation (existing behavior)
    if args.demos_path:
        demos_np, cond_text = load_demos_from_pkl(Path(args.demos_path))
        demos_norm = _normalize_obs(demos_np, dataset)
        demos = torch.tensor(demos_norm, device=args.device, dtype=torch.float32).unsqueeze(0)  # [1, M, D]
        cond_texts = [cond_text] if cond_text else ["unknown"]
        dataset_name = Path(args.demos_path).name
        is_training = False
    else:
        sampler = DemoSetSampler(dataset, device=args.device)
        batch = sampler.sample(batch_size=1, demos_per_task=demos_per_task, return_target=True)
        if args.autoencode_latents and args.autoencode_same_demo:
            cond_input = batch.targets.unsqueeze(1).to(args.device)
        else:
            cond_input = batch.demos.to(args.device)
        demos = cond_input
        cond_texts = batch.concept_texts
        dataset_name = "training_concepts"
        is_training = True

    all_samples, cond_texts_eval, cond_z, dummy_cond = _eval_single(demos, cond_texts, dataset_name, is_training)

    # Visualization: match baseline renderer.composite if available
    results_dir = args.results_dir or ckpt_path.parent
    render_path = Path(results_dir) / f"eval_vis_{Path(args.demos_path).stem if args.demos_path else 'train'}_{args.n_samples}.png"
    try:
        render_config = load_config(ckpt_path.parent, "render_config.pkl")
        renderer = render_config()
        n_plot = min(8, len(all_samples))
        cond_for_plot = cond_texts_eval
        if isinstance(cond_for_plot, str):
            cond_for_plot = [cond_for_plot] * n_plot
        elif isinstance(cond_for_plot, (list, tuple)) and len(cond_for_plot) == 1:
            cond_for_plot = cond_for_plot * n_plot
        renderer.composite(str(render_path), np.array(all_samples)[:n_plot], np.array(cond_for_plot)[:n_plot])
        print(f"[ eval_set_encoder ] Saved visualization to {render_path}")
    except Exception as e:
        print(f"[ eval_set_encoder ] Visualization skipped: {e}")

    if args.use_swap_diagnostic and cond_z.shape[1] > 1:
        cond_swapped = torch.flip(cond_z, dims=[1])
        samples_swapped = diffusion.p_sample_loop(
            shape=(args.n_samples, obs_dim),
            cond=cond_swapped.repeat(args.n_samples, 1, 1),
            dummy_cond=dummy_cond.repeat(args.n_samples, 1),
            verbose=False,
        )
        traj_swapped = to_np(samples_swapped.trajectories)
        all_samples_swapped = dataset.unnormalize(traj_swapped)
        print("[ swap diagnostic ]")
        evaluate_success(all_samples_swapped, cond_texts_eval, dataset_name, is_training)


if __name__ == "__main__":
    main()
