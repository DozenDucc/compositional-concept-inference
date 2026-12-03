# COIN: Few-shot Task Learning via Compositional Concept Inference

Code for the NeurIPS 2026 paper *Few-shot Task Learning via Compositional Concept Inference* (Hanming Ye, Yiding Song, Yilun Du).

COIN learns a new task by inferring its concepts from demonstrations. A demonstration encoder maps demonstrations to concept latents, and a diffusion policy generates actions by summing one noise prediction per latent. Encoder and policy are trained only through the policy's denoising loss, with the context demonstration sampled independently of the trajectory being denoised.

| Directory | Paper | Contents |
| --- | --- | --- |
| [`libero/`](libero) | Section 5 | LIBERO manipulation: full-data training, few-shot fine-tuning, evaluation, and the baselines and variants |
| [`concept_domains/`](concept_domains) | Section 4 | Object rearrangement, including the composition-rule experiment; see its own README |

## LIBERO

### Install

Tested with Python 3.12, CUDA 12.8, and PyTorch 2.7.0 on Ubuntu.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r libero/requirements.txt
```

The code uses `libero==0.1.1`, the packaged release of LIBERO. On first import it asks whether to use a custom dataset folder (answer `N` to keep the default, or `Y` to point it at `$DATA`), and it downloads the simulation assets from the Hugging Face Hub the first time an environment is built.

Rendering uses MuJoCo. `MUJOCO_GL=egl` (the default in our scripts) renders on the GPU and needs NVIDIA's EGL library (`libnvidia-gl-<driver>`); `MUJOCO_GL=osmesa` renders on the CPU and is about ten times slower.

### Data

Download LIBERO-100 (which contains LIBERO-90 and LIBERO-Long) with LIBERO's script, then create the LIBERO-80 / held-out split used for the few-shot experiments (task indices 0–79 and 80–89):

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git   # only for its download script
python LIBERO/benchmark_scripts/download_libero_datasets.py --datasets libero_100 --download-dir $DATA --use-huggingface
python libero/tools/make_splits.py $DATA
```

### Training and evaluation

Run the scripts from `libero/`, with `DATA` pointing at the dataset root and `OUT` at an output directory. Training runs use one A100 40GB GPU.

| Run | Commands |
| --- | --- |
| LIBERO-90, full data | `scripts/train_libero90.sh`, then `CKPT=$OUT/coin_libero90_rn50/checkpoint_epoch_0019.pt scripts/eval_libero90.sh` |
| Few-shot base model | `scripts/pretrain_libero80.sh` (fine-tuning starts from epoch 19) |
| Few-shot fine-tuning | `K=1 DRAW=draw0 scripts/finetune_heldout.sh`, then `CKPT=.../checkpoint_epoch_0049.pt K=1 DRAW=draw0 scripts/eval_heldout.sh` |
| Baselines and variants | add the flags below to the matching training command |

`draws/` holds the demonstration subsets for every budget: three draws at one demonstration (`draw0`–`draw2`) and two at 5, 10, and 25 (`drawA`, `drawB`). Evaluation of a few-shot run conditions the encoder only on the run's own demonstrations; `eval_heldout.sh` builds that pool with `tools/build_kdemo_pool.py`.

| Variant | Flags added to the COIN command |
| --- | --- |
| Task label (one-hot) | `--task_embedding_format task_id --n_primitives 0 --compose_n_demos 0` |
| Language, frozen T5 | `--task_embedding_format t5 --n_primitives 0 --compose_n_demos 0` |
| Language, trainable T5 | `--encoder_type t5 --compose_n_demos 0` |
| TecNets-style embedding | `--encoder_type tecnet --average_latents --tecnet_margin 0.1 --tecnet_loss_weight 1.0` |
| Variational encoder | `--encoder_type vae --vae_kl_weight 1e-4` |
| In-context (demonstration frames) | `--encoder_type frames` |
| Concatenated latents | `--n_primitives 2 --latent_dim 64 --slot_mode concat` |
| Context fixed to one demonstration pair | `--fixed_demo_indices` |
| Context equal to the target trajectory | `--autoencode_context` |

Evaluation uses 20 rollouts per task and DDIM sampling with 10 steps.

### Checkpoints

Trained checkpoints will be released separately; this section will link to them.

## License

This code is released under the MIT License (see `LICENSE`). Parts are adapted from other projects; see `THIRD_PARTY_NOTICES.md`.

## Citation

```bibtex
@inproceedings{ye2026coin,
  title     = {Few-shot Task Learning via Compositional Concept Inference},
  author    = {Ye, Hanming and Song, Yiding and Du, Yilun},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
