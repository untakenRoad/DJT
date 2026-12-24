# Unifying Latent Denoiser with Decoder Makes Robust Image Generation

**DJT (Denoise-decode Joint Transformer)** · PyTorch implementation

[Paper](https://arxiv.org/html/2612.36551) | [Project Page](https://djt-gen.github.io/) | [Hugging Face](https://huggingface.co/untakenRoad/DJT/tree/main)

DJT jointly learns latent denoising and image reconstruction with a shared Transformer backbone and two lightweight task-specific heads. During training, a Bernoulli router assigns each example to either denoising or reconstruction. During generation, DJT iteratively denoises a latent and then switches to reconstruction mode to decode the final latent into an image.

## ImageNet results

The paper reports results on 50,000 class-balanced samples at 256 × 256 resolution.

| Model | Epochs | Parameters | gFID ↓ (unguided) | gFID ↓ (guided) |
| --- | ---: | ---: | ---: | ---: |
| DJT-XL | 800 | 870M | 1.29 | **0.97** |

Both DJT variants use a frozen DINOv2-B encoder with registers. The S and XL variants use 12 and 28 shared Transformer blocks, respectively, with a two-block denoising head and a two-block decoding head.

## Installation

Clone the repository and create the environment.

```bash
git clone https://github.com/untakenRoad/DJT.git
cd DJT

conda env create -f environment.yml -n djt
conda activate djt
python -m pip install -r requirements.txt
```

Training and sampling require CUDA-capable GPUs. Run all commands below from the repository root.

## Data and pretrained assets

### DJT checkpoints

Pretrained DJT checkpoints for 256 × 256 ImageNet are available on [Hugging Face](https://huggingface.co/untakenRoad/DJT/tree/main).

| Model | Epoch | Checkpoint | Usage |
| --- | ---: | --- | --- |
| DJT-S | 100 | [ep-0000100.pt](https://huggingface.co/untakenRoad/DJT/blob/main/DJT-S/ep-0000100.pt) | Generation and reconstruction |
| DJT-XL | 800 | [ep-0000800.pt](https://huggingface.co/untakenRoad/DJT/blob/main/DJT-XL/ep-0000800.pt) | Generation and reconstruction |
| DJT-S | 14 | [ep-0000014.pt](https://huggingface.co/untakenRoad/DJT/blob/main/DJT-S/ep-0000014.pt) | Autoguidance for DJT-XL |

Download the checkpoints into the local `checkpoints/` directory using the Hugging Face CLI. You can download individual files by specifying only the desired checkpoint path.

```bash
hf download untakenRoad/DJT \
  DJT-S/ep-0000100.pt \
  DJT-XL/ep-0000800.pt \
  DJT-S/ep-0000014.pt \
  --local-dir checkpoints
```

### ImageNet

Prepare ImageNet-1K in ImageFolder format, with a subdirectory for each class in each split.

```text
data/imagenet/
  train/
    <class_id>/
      <image_files>
  val/
    <class_id>/
      <image_files>
```

The training and reconstruction scripts also support Hugging Face Parquet datasets containing `train-*.parquet` and `validation-*.parquet` files with `image` and `label` fields. Pass the directory containing the Parquet files as the data path.

### Encoder and normalization statistics

The DINOv2-B encoder is loaded from `facebook/dinov2-with-registers-base`. Download the latent normalization statistics and the pretrained discriminator backbone from the original RAE model collection.

```bash
hf download nyu-visionx/RAE-collections \
  stats/dinov2/wReg_base/imagenet1k/stat.pt \
  discs/dino_vit_small_patch8_224.pth \
  --local-dir models
```

The discriminator weights are required for adversarial training. The perceptual-loss weights are downloaded automatically on first use.

For 512 × 512 models, use the corresponding normalization statistics at `models/stats/dinov2/wReg_base/imagenet1k_512/stat.pt`. You can also compute latent normalization statistics with the encoder-only configurations:

```bash
torchrun --standalone --nproc_per_node=8 src/calculate_stat.py \
  --config configs/encoders/DINOv2-B-256.yaml \
  --data-path data/imagenet/train \
  --image-size 256
```

Set `encoder.params.normalization_stat_path` in the training configuration to the resulting `normalization_stats.pt` file. For 512 × 512, use `configs/encoders/DINOv2-B-512.yaml` and `--image-size 512`.

## Training

The main training entry point is [src/train.py](src/train.py). Model architecture, optimization, task routing, losses, and sampling are controlled by YAML configuration files.

| Model | Resolution | Configuration |
| --- | --- | --- |
| DJT-S | 256 × 256 | [S](configs/DJT-S-256.yaml) |
| DJT-XL | 256 × 256 | [XL](configs/DJT-XL-256.yaml) |
| DJT-S | 512 × 512 | [S-512](configs/DJT-S-512.yaml) |

The paper uses FP32 training, a global batch size of 1,024, and a reconstruction routing probability of 0.1. The learning rate is held at 2 × 10⁻⁴ for 40 epochs, then decays linearly to 2 × 10⁻⁵ at epoch 800. Reconstruction is optimized using L1, LPIPS, ConvNeXt-S perceptual, and adversarial losses.

The S and XL configurations use the paper's 100-epoch and 800-epoch settings, respectively, with `training.recon_prob: 0.1`. Before launching training, adjust the following settings for your experiment.

- Adjust `training.grad_accum_steps` to fit your GPU memory while maintaining the desired global batch size.
- Set `eval.data_path` to the ImageNet validation split. The configurations use the bundled Inception reference statistics for the corresponding resolution. Remove the `eval` section if online evaluation is disabled.

The [XL autoguidance configuration](configs/DJT-XL-256-AG.yaml) is intended for inference with pretrained DJT checkpoints.

The following command trains DJT-S on eight GPUs.

```bash
export EXPERIMENT_NAME=DJT-S-256

torchrun --standalone --nproc_per_node=8 src/train.py \
  --config configs/DJT-S-256.yaml \
  --data-path data/imagenet/train \
  --results-dir results \
  --image-size 256 \
  --precision fp32
```

To train DJT-XL, select the XL configuration and use a different experiment name. To train at 512 × 512 resolution, select the S-512 configuration and pass `--image-size 512`. Set `training.grad_accum_steps` to 1 for 16 GPUs or adjust it to the available memory.

The launcher scripts under `scripts/` provide equivalent commands. For example, `DATA_PATH=data/imagenet/train NPROC_PER_NODE=8 bash scripts/train.sh`. Add `--wandb` to enable logging after authenticating with your own Weights & Biases account.

Checkpoints are saved to `results/$EXPERIMENT_NAME/checkpoints/`. Training resumes from the latest checkpoint when the same experiment directory is used. For optional Weights & Biases logging, configure your own account using the `ENTITY` and `PROJECT` environment variables and pass `--wandb`.

## Sampling

DJT checkpoint files are required for inference. Provide a trained DJT checkpoint via `--ckpt`. The examples below use the paths from the [checkpoint download instructions](#djt-checkpoints). EMA weights are loaded when available in the checkpoint.

### Class-conditional generation

```bash
python src/sample.py \
  --config configs/DJT-XL-256.yaml \
  --ckpt checkpoints/DJT-XL/ep-0000800.pt \
  --mode generation \
  --class-labels 207,360,88,979 \
  --seed 42 \
  --out generation.png
```

Set `guidance.scale` to 1.0 for unguided generation.

For DJT-XL with autoguidance, use [DJT-XL-256-AG.yaml](configs/DJT-XL-256-AG.yaml), which defaults to `guidance.scale: 1.44`. Set `guidance.guidance_model.ckpt` to `checkpoints/DJT-S/ep-0000014.pt` and provide the main checkpoint `checkpoints/DJT-XL/ep-0000800.pt` via `--ckpt`. For the guided DJT-S experiment, use the S model configuration and copy the `guidance` section from the XL autoguidance configuration. This experiment requires an additional DJT-S checkpoint from epoch 20. Set the guidance checkpoint to that file and the scale to 1.81.

### Image reconstruction

```bash
python src/sample.py \
  --config configs/DJT-S-256.yaml \
  --ckpt checkpoints/DJT-S/ep-0000100.pt \
  --mode reconstruction \
  --data-path data/imagenet/val \
  --num 8 \
  --out reconstruction.png
```

The output grid shows the original images in the first row and their reconstructions in the second row.

## Evaluation

Generate 50,000 class-balanced samples (50 per ImageNet class) with the Euler ODE sampler and 50 function evaluations.

```bash
export SAVE_FOLDER=DJT-XL-unguided

torchrun --standalone --nproc_per_node=8 src/sample_ddp.py \
  --config configs/DJT-XL-256.yaml \
  --ckpt checkpoints/DJT-XL/ep-0000800.pt \
  --sample-dir samples \
  --num-fid-samples 50000 \
  --label-sampling equal \
  --per-proc-batch-size 32 \
  --precision fp32
```

The sampler saves individual PNG images and an evaluation-ready NPZ file at `samples/DJT-XL-unguided.npz`. Adjust the per-GPU batch size as needed.

For local gFID evaluation, use the bundled ImageNet reference statistics in `fid_stats/` and the FID implementation.

```bash
PYTHONPATH=src python -m eval.fid \
  --arr1 samples/DJT-XL-unguided.npz \
  --ref fid_stats/jit_in256_stats.npz
```

For 512 × 512 samples, use `--ref fid_stats/jit_in512_stats.npz`.

The generated NPZ is also compatible with the [ADM evaluation suite](https://github.com/openai/guided-diffusion) for FID, Inception Score, precision, and recall. Online evaluation during training supports rFID, PSNR, and SSIM on ImageNet validation images.

## Code structure

- `src/models/djt.py` — shared Transformer backbone and task-specific heads.
- `src/models/decoders/` — ViT-MAE pixel decoding layers used by the reconstruction head.
- `src/encoders/` — frozen image encoder, latent augmentation, and normalization.
- `src/transport/` — flow-matching objective and ODE/SDE samplers.
- `src/train.py` — joint denoising and reconstruction training.
- `src/sample.py` — single-GPU generation and reconstruction.
- `src/sample_ddp.py` — distributed generation for FID evaluation.
- `src/eval/` — distributed evaluation and image metrics.
- `src/disc/` — adversarial and perceptual losses.
- `configs/` — DJT and encoder configurations.
- `fid_stats/` — ImageNet Inception reference statistics for 256 × 256 and 512 × 512 evaluation.

The `encoder` and `model` sections of each DJT configuration define the frozen encoder and the joint Transformer. Existing DJT model weights can be loaded using the corresponding updated model configuration.

## Citation

If you use DJT in your research, please cite:

```bibtex
@misc{wang2026unifyinglatentdenoiserdecoder,
  title={Unifying Latent Denoiser with Decoder Makes Robust Image Generation},
  author={Lu Wang and Tianren Ma and Mu Zhang and Qixiang Ye},
  year={2026},
  eprint={2612.36551},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.36551},
}
```

## Acknowledgements

DJT is built upon [RAE](https://github.com/bytetriper/RAE), [SiT](https://github.com/willisma/sit), [DDT](https://github.com/MCG-NJU/DDT), [LightningDiT](https://github.com/hustvl/LightningDiT/), and [MAE](https://github.com/facebookresearch/mae). Our ConvNeXt-based perceptual loss is inspired by the logits-based perceptual loss in [MaskBit](https://github.com/markweberdev/maskbit). We thank their authors for making their implementations available.

## License

This project is distributed under the [MIT License](LICENSE). The adapted ViT-MAE code retains its original Apache 2.0 license notices.
