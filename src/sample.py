# Licensed under the MIT license.
"""Single-GPU DJT generation and image reconstruction."""
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import math
from time import time

import torch
from omegaconf import OmegaConf
from torchvision import transforms
from torchvision.utils import make_grid, save_image

from utils.model_utils import instantiate_from_config
from utils.train_utils import parse_configs, center_crop_arr, build_image_dataset
from encoders import LatentEncoder
from models import DJTModelProtocol
from transport import create_transport, Sampler

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _build_sampler(transport_config, sampler_config, time_dist_shift):
    transport_params = dict((transport_config or {}).get("params", {}))
    transport_params.pop("time_dist_shift", None)
    transport = create_transport(**transport_params, time_dist_shift=time_dist_shift)
    sampler = Sampler(transport)
    mode = str((sampler_config or {}).get("mode", "ODE")).upper()
    params = dict((sampler_config or {}).get("params", {}))
    if mode == "ODE":
        return sampler.sample_ode(**params)
    if mode == "SDE":
        return sampler.sample_sde(**params)
    raise NotImplementedError(f"Invalid sampling mode {mode}.")


@torch.no_grad()
def _decode(model, latents, enc_mean, enc_std):
    """Decode normalized latents into image-space pixels in [0, 1]."""
    n = latents.shape[0]
    y = torch.zeros(n, dtype=torch.long, device=latents.device)
    mode = torch.ones(n, dtype=torch.long, device=latents.device)
    s = model.backbone(latents, torch.zeros(n, device=latents.device), y, mode_id=mode)
    pix = model.recon_head(s)
    return (pix * enc_std + enc_mean).clamp(0, 1)


@torch.no_grad()
def generate(args, model, sample_fn, guidance_config, misc, latent_size, enc_mean, enc_std, device):
    num_classes = int(misc.get("num_classes", 1000))
    null_label = int(misc.get("null_label", num_classes))

    if args.class_labels:
        labels = [int(x) for x in args.class_labels.split(",") if x != ""]
        y = torch.tensor(labels, device=device, dtype=torch.long)
    else:
        y = torch.randint(0, num_classes, (args.num,), device=device, dtype=torch.long)
    n = y.numel()

    z = torch.randn(n, *latent_size, device=device)

    guidance_scale = float(guidance_config.get("scale", 1.0))
    guidance_method = str(guidance_config.get("method", "cfg"))
    t_min = float(guidance_config.get("t_min", 0.0))
    t_max = float(guidance_config.get("t_max", 1.0))
    use_guidance = guidance_scale > 1.0

    if use_guidance:
        z = torch.cat([z, z], dim=0)
        y_in = torch.cat([y, torch.full((n,), null_label, device=device, dtype=torch.long)], dim=0)
        model_kwargs = dict(y=y_in, cfg_scale=guidance_scale, cfg_interval=(t_min, t_max))
        if guidance_method == "autoguidance":
            guid_cfg = guidance_config.get("guidance_model", None)
            assert guid_cfg is not None, "autoguidance requires guidance.guidance_model in the config."
            guid_model: DJTModelProtocol = instantiate_from_config(guid_cfg).to(device)
            guid_model.eval()
            model_kwargs["additional_model_forward"] = guid_model.forward
            model_fwd = model.forward_with_autoguidance
        else:
            model_fwd = model.forward_with_cfg
    else:
        model_kwargs = dict(y=y)
        model_fwd = model.forward

    t0 = time()
    latents = sample_fn(z, model_fwd, **model_kwargs)[-1]
    if use_guidance:
        latents, _ = latents.chunk(2, dim=0)
    pix = _decode(model, latents, enc_mean, enc_std).float().cpu()
    print(f"Sampled {n} images (guidance={guidance_scale}) in {time() - t0:.2f}s.")
    save_image(pix, args.out, nrow=min(n, 8))
    print(f"Saved generation grid to {args.out}.")


@torch.no_grad()
def reconstruct(args, encoder, model, latent_size, enc_mean, enc_std, device):
    if args.data_path is None:
        raise ValueError("--data-path (an ImageFolder) is required for --mode reconstruction.")
    transform = transforms.Compose([
        transforms.Lambda(lambda im: center_crop_arr(im, args.image_size)),
        transforms.ToTensor(),
    ])
    dataset = build_image_dataset(args.data_path, transform=transform, split="validation")
    n = min(args.num, len(dataset))
    imgs = torch.stack([dataset[i][0] for i in range(n)], dim=0).to(device)

    z = encoder.encode(imgs)
    rec = _decode(model, z, enc_mean, enc_std)
    grid = make_grid(torch.cat([imgs.cpu(), rec.float().cpu()], dim=0), nrow=n)
    save_image(grid, args.out)
    print(f"Saved reconstruction grid (top: input, bottom: recon) of {n} images to {args.out}.")


def main(args):
    torch.manual_seed(args.seed)
    torch.set_grad_enabled(False)
    if not torch.cuda.is_available():
        raise RuntimeError("Sampling requires a GPU.")
    device = torch.device("cuda")

    cfg = OmegaConf.load(args.config)
    (encoder_config, model_config, transport_config, sampler_config,
     guidance_config, misc, _, _) = parse_configs(cfg)
    if encoder_config is None or model_config is None:
        raise ValueError("Config must provide both encoder and model sections.")
    if args.ckpt:
        model_config["ckpt"] = args.ckpt
    misc = {} if misc is None else dict(misc)
    guidance_config = {} if guidance_config is None else dict(guidance_config)

    latent_size = tuple(int(d) for d in misc.get("latent_size", (768, 16, 16)))
    shift_dim = misc.get("time_dist_shift_dim", math.prod(latent_size))
    shift_base = misc.get("time_dist_shift_base", 4096)
    time_dist_shift = math.sqrt(shift_dim / shift_base)

    encoder: LatentEncoder = instantiate_from_config(encoder_config).to(device)
    encoder.eval()
    model: DJTModelProtocol = instantiate_from_config(model_config).to(device)
    model.eval()
    enc_mean = encoder.encoder_mean.to(device)
    enc_std = encoder.encoder_std.to(device)

    if args.out is None:
        args.out = f"sample_{args.mode}.png"

    if args.mode == "generation":
        sample_fn = _build_sampler(transport_config, sampler_config, time_dist_shift)
        generate(args, model, sample_fn, guidance_config, misc, latent_size, enc_mean, enc_std, device)
    elif args.mode == "reconstruction":
        reconstruct(args, encoder, model, latent_size, enc_mean, enc_std, device)
    else:
        raise ValueError(f"Unknown --mode {args.mode}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DJT single-GPU inference.")
    parser.add_argument("--config", type=str, required=True, help="Path to the DJT config file.")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Checkpoint path (overrides model.ckpt; EMA weights are loaded).")
    parser.add_argument("--mode", type=str, choices=["generation", "reconstruction"], default="generation")
    parser.add_argument("--num", type=int, default=8, help="Number of images (recon, or gen when no --class-labels).")
    parser.add_argument("--class-labels", type=str, default=None,
                        help="Comma-separated class ids for generation, e.g. '207,360,88'.")
    parser.add_argument("--data-path", type=str, default=None, help="ImageFolder for --mode reconstruction.")
    parser.add_argument("--out", type=str, default=None, help="Output PNG path.")
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(args)
