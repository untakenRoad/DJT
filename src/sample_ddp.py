# Licensed under the MIT license.
"""Distributed DJT generation and NPZ export for FID evaluation."""
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import math

import torch
import torch.distributed as dist
from PIL import Image
from torch.cuda.amp import autocast
from tqdm import tqdm
from omegaconf import OmegaConf

from utils.model_utils import instantiate_from_config
from utils.train_utils import parse_configs
from encoders import LatentEncoder
from models import DJTModelProtocol
from transport import create_transport, Sampler
from utils.sampling_utils import build_label_sampler, create_npz_from_sample_folder
from sample import _decode


def _to_uint8(samples: torch.Tensor):
    """(B,3,H,W) float in [0,1] -> (B,H,W,3) uint8 numpy, matching sample_ddp's NPZ packer."""
    return samples.mul(255).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError("DDP sampling requires at least one GPU. Use sample.py otherwise.")
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32
    torch.set_grad_enabled(False)

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device_idx = rank % torch.cuda.device_count()
    torch.cuda.set_device(device_idx)
    device = torch.device("cuda", device_idx)

    seed = args.global_seed * world_size + rank
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    if rank == 0:
        print(f"Starting rank={rank}, seed={seed}, world_size={world_size}.")

    use_bf16 = args.precision == "bf16"
    if use_bf16 and not torch.cuda.is_bf16_supported():
        raise ValueError("Requested bf16 but the CUDA device does not support bfloat16.")
    autocast_kwargs = dict(dtype=torch.bfloat16, enabled=use_bf16)

    cfg = OmegaConf.load(args.config)
    (encoder_config, model_config, transport_config, sampler_config,
     guidance_config, misc, _, _) = parse_configs(cfg)
    if encoder_config is None or model_config is None:
        raise ValueError("Config must provide both encoder and model sections.")
    if args.ckpt:
        model_config["ckpt"] = args.ckpt

    misc = {} if misc is None else dict(misc)

    latent_size = tuple(int(d) for d in misc.get("latent_size", (768, 16, 16)))
    shift_dim = misc.get("time_dist_shift_dim", math.prod(latent_size))
    shift_base = misc.get("time_dist_shift_base", 4096)
    time_dist_shift = math.sqrt(shift_dim / shift_base)
    if rank == 0:
        print(f"Using time_dist_shift={time_dist_shift:.4f}.")

    encoder: LatentEncoder = instantiate_from_config(encoder_config).to(device)
    model: DJTModelProtocol = instantiate_from_config(model_config).to(device)
    encoder.eval()
    model.eval()
    enc_mean = encoder.encoder_mean.to(device)
    enc_std = encoder.encoder_std.to(device)

    transport_params = dict((transport_config or {}).get("params", {}))
    transport_params.pop("time_dist_shift", None)
    transport = create_transport(**transport_params, time_dist_shift=time_dist_shift)
    sampler = Sampler(transport)
    sampler_config = {} if sampler_config is None else dict(sampler_config)
    mode = str(sampler_config.get("mode", "ODE")).upper()
    sampler_params = dict(sampler_config.get("params", {}))
    if mode == "ODE":
        sample_fn = sampler.sample_ode(**sampler_params)
    elif mode == "SDE":
        sample_fn = sampler.sample_sde(**sampler_params)
    else:
        raise NotImplementedError(f"Invalid sampling mode {mode}.")

    guidance_config = {} if guidance_config is None else dict(guidance_config)
    guidance_scale = float(guidance_config.get("scale", 1.0))
    guidance_method = str(guidance_config.get("method", "cfg"))
    t_min = float(guidance_config.get("t_min", 0.0))
    t_max = float(guidance_config.get("t_max", 1.0))
    using_cfg = guidance_scale > 1.0

    guid_model_forward = None
    if using_cfg and guidance_method == "autoguidance":
        guid_cfg = guidance_config.get("guidance_model")
        if guid_cfg is None:
            raise ValueError("autoguidance requires guidance.guidance_model in the config.")
        guid_model: DJTModelProtocol = instantiate_from_config(guid_cfg).to(device)
        guid_model.eval()
        guid_model_forward = guid_model.forward

    num_classes = int(misc.get("num_classes", 1000))
    null_label = int(misc.get("null_label", num_classes))

    guidance_tag = f"cfg-{guidance_scale:.2f}"
    folder_name = f"djt-{guidance_tag}-bs{args.per_proc_batch_size}-{mode}-{args.precision}"
    sample_folder_dir = os.path.join(args.sample_dir, os.environ.get("SAVE_FOLDER", folder_name))
    if rank == 0:
        os.makedirs(sample_folder_dir, exist_ok=True)
        print(f"Saving .png samples at {sample_folder_dir}")
    dist.barrier()

    n = args.per_proc_batch_size
    global_batch_size = n * world_size
    total_samples = int(math.ceil(args.num_fid_samples / global_batch_size) * global_batch_size)
    if rank == 0:
        print(f"Total images to sample: {total_samples}")
    if total_samples % world_size != 0:
        raise ValueError("Total samples must be divisible by world size.")
    samples_needed_this_gpu = total_samples // world_size
    if samples_needed_this_gpu % n != 0:
        raise ValueError("Per-rank sample count must be divisible by the per-GPU batch size.")
    iterations = samples_needed_this_gpu // n
    pbar = tqdm(range(iterations)) if rank == 0 else range(iterations)
    total = 0

    label_sampler = build_label_sampler(
        args.label_sampling, num_classes, args.num_fid_samples, total_samples,
        samples_needed_this_gpu, n, device, rank, iterations, args.global_seed,
    )

    for step_idx in pbar:
        with autocast(**autocast_kwargs):
            z = torch.randn(n, *latent_size, device=device)
            y = label_sampler(step_idx)
            model_kwargs = dict(y=y)
            model_fn = model.forward
            if using_cfg:
                z = torch.cat([z, z], dim=0)
                y = torch.cat([y, torch.full((n,), null_label, device=device, dtype=y.dtype)], dim=0)
                model_kwargs = dict(y=y, cfg_scale=guidance_scale, cfg_interval=(t_min, t_max))
                if guidance_method == "autoguidance":
                    model_kwargs["additional_model_forward"] = guid_model_forward
                    model_fn = model.forward_with_autoguidance
                else:
                    model_fn = model.forward_with_cfg

            latents = sample_fn(z, model_fn, **model_kwargs)[-1]
            if using_cfg:
                latents, _ = latents.chunk(2, dim=0)
            packed = _to_uint8(_decode(model, latents, enc_mean, enc_std))

        for local_idx, sample in enumerate(packed):
            index = local_idx * world_size + rank + total
            Image.fromarray(sample).save(f"{sample_folder_dir}/{index:06d}.png")
        total += global_batch_size
        dist.barrier()

    dist.barrier()
    if rank == 0:
        create_npz_from_sample_folder(sample_folder_dir, args.num_fid_samples)
        print("Done.")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DJT distributed sampling -> NPZ for FID.")
    parser.add_argument("--config", type=str, required=True, help="Path to the DJT config file.")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Checkpoint path (overrides model.ckpt; EMA weights are loaded).")
    parser.add_argument("--sample-dir", type=str, default="samples")
    parser.add_argument("--per-proc-batch-size", type=int, default=64)
    parser.add_argument("--num-fid-samples", type=int, default=50_000)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--precision", type=str, choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--label-sampling", type=str, choices=["random", "equal"], default="equal")
    args = parser.parse_args()
    main(args)
