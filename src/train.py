# Licensed under the MIT license.
"""Train DJT with per-example Bernoulli routing between denoising and reconstruction.

Each micro-batch shares one backbone pass. Each task head processes its routed subset.
The optimizer, EMA and scheduler advance at gradient accumulation boundaries.
"""
from __future__ import annotations

import argparse
import contextlib
import logging
import math
import os
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from time import time
from typing import Dict, Optional, Tuple

import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.distributed as dist
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import Subset
from torchvision import transforms
from torchvision.utils import make_grid, save_image
from omegaconf import OmegaConf

from encoders import LatentEncoder
from models import DJTModelProtocol
from transport import create_transport, Sampler
from disc import (PerceptualLoss, DiffAug, build_discriminator,
                  hinge_d_loss, vanilla_d_loss, vanilla_g_loss)

from utils import wandb_utils
from utils.model_utils import instantiate_from_config
from utils.train_utils import *
from utils.optim_utils import build_optimizer, build_scheduler
from utils.resume_utils import *
from utils.wandb_utils import *
from utils.dist_utils import *
from utils.gan_utils import DiscriminatorBatchBuffer

def calculate_adaptive_weight(recon_loss, gan_loss, layer, max_d_weight: float = 1e4):
    """VQGAN adaptive GAN weight: balance recon vs GAN gradients at the decoder's last layer."""
    recon_grads = torch.autograd.grad(recon_loss, layer, retain_graph=True)[0]
    gan_grads = torch.autograd.grad(gan_loss, layer, retain_graph=True)[0]
    d_weight = torch.norm(recon_grads) / (torch.norm(gan_grads) + 1e-6)
    return torch.clamp(d_weight, 0.0, max_d_weight).detach()


def select_gan_losses(disc_kind: str, gen_kind: str):
    disc_loss_fn = {"hinge": hinge_d_loss, "vanilla": vanilla_d_loss}.get(disc_kind)
    if disc_loss_fn is None:
        raise ValueError(f"Unsupported discriminator loss '{disc_kind}'")
    if gen_kind != "vanilla":
        raise ValueError(f"Unsupported generator loss '{gen_kind}'")
    return disc_loss_fn, vanilla_g_loss


# Checkpointing
def save_checkpoint(path, step, epoch, model, ema_model, optimizer, scheduler,
                    disc=None, disc_optimizer=None, disc_scheduler=None) -> None:
    state = {
        "step": step,
        "epoch": epoch,
        "model": model.module.state_dict(),
        "ema": ema_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
    }
    if disc is not None:
        state["disc"] = disc.state_dict()
        state["disc_optimizer"] = disc_optimizer.state_dict()
        state["disc_scheduler"] = disc_scheduler.state_dict() if disc_scheduler is not None else None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path, model, ema_model, optimizer, scheduler,
                    disc=None, disc_optimizer=None, disc_scheduler=None) -> Tuple[int, int]:
    checkpoint = torch.load(path, map_location="cpu")
    model.module.load_state_dict(checkpoint["model"])
    ema_model.load_state_dict(checkpoint["ema"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    # Pre-GAN checkpoints leave the discriminator freshly initialized.
    if disc is not None and "disc" in checkpoint:
        disc.load_state_dict(checkpoint["disc"])
        disc_optimizer.load_state_dict(checkpoint["disc_optimizer"])
        if disc_scheduler is not None and checkpoint.get("disc_scheduler") is not None:
            disc_scheduler.load_state_dict(checkpoint["disc_scheduler"])
    return checkpoint.get("epoch", 0), checkpoint.get("step", 0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DJT training.")
    parser.add_argument("--config", type=str, required=True, help="YAML with encoder, model sections.")
    parser.add_argument("--data-path", type=Path, required=True, help="ImageFolder training split.")
    parser.add_argument("--results-dir", type=str, default="ckpts", help="Directory for training outputs.")
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256, help="Input resolution.")
    parser.add_argument("--precision", type=str, choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging.")
    parser.add_argument("--compile", action="store_true", help="torch.compile encoder.encode and model.")
    parser.add_argument("--global-seed", type=int, default=None, help="Override training.global_seed.")
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires at least one GPU.")
    rank, world_size, device = setup_distributed()

    full_cfg = OmegaConf.load(args.config)
    (encoder_config, model_config, transport_config, sampler_config,
     guidance_config, misc_config, training_config, eval_config) = parse_configs(full_cfg)
    if encoder_config is None or model_config is None:
        raise ValueError("Config must provide both encoder and model sections.")

    def to_dict(section):
        return {} if section is None else OmegaConf.to_container(section, resolve=True)

    misc = to_dict(misc_config)
    transport_cfg = to_dict(transport_config)
    sampler_cfg = to_dict(sampler_config)
    training_cfg = to_dict(training_config)

    # Perceptual loss
    perceptual_weight = float(training_cfg.get("perceptual_weight", 0.0))
    lpips_start_epoch = int(training_cfg.get("lpips_start", 0))
    lpips_weight = float(training_cfg.get("lpips_weight", 1.0))
    convnext_weight = float(training_cfg.get("convnext_weight", 0.0))

    # Optional reconstruction GAN loss
    gan_section = full_cfg.get("gan", None)
    gan_cfg = to_dict(gan_section) if gan_section is not None else {}
    disc_cfg = dict(gan_cfg.get("disc", {})) if gan_cfg else {}
    loss_cfg = gan_cfg.get("loss", {}) if gan_cfg else {}
    disc_weight = float(loss_cfg.get("disc_weight", 0.0))
    gan_enabled = bool(gan_cfg) and bool(disc_cfg) and disc_weight > 0.0
    gan_start_epoch = int(loss_cfg.get("disc_start", 8))  # start of generator GAN loss
    disc_update_epoch = int(loss_cfg.get("disc_upd_start", gan_start_epoch))  # start of D training
    max_d_weight = float(loss_cfg.get("max_d_weight", 1e4))
    disc_updates = int(loss_cfg.get("disc_updates", 1))  # D steps per G step
    disc_loss_type = loss_cfg.get("disc_loss", "hinge")
    gen_loss_type = loss_cfg.get("gen_loss", "vanilla")
    # Reuse detached reconstructions by default, or regenerate with updated weights.
    disc_fresh_recon = bool(loss_cfg.get("disc_fresh_recon", False))

    # Task routing and loss weights
    recon_prob = float(training_cfg.get("recon_prob", 0.2))
    gen_weight = float(training_cfg.get("gen_weight", 1.0))
    recon_weight = float(training_cfg.get("recon_weight", 1.0))

    # Latent dimensions and transport settings
    num_classes = int(misc.get("num_classes", 1000))
    latent_size = tuple(int(d) for d in misc.get("latent_size", (768, 16, 16)))
    shift_dim = misc.get("time_dist_shift_dim", math.prod(latent_size))
    shift_base = misc.get("time_dist_shift_base", 4096)
    time_dist_shift = math.sqrt(shift_dim / shift_base)

    # Training and batch size
    grad_accum_steps = int(training_cfg.get("grad_accum_steps", 1))
    if grad_accum_steps < 1:
        raise ValueError("Gradient accumulation steps must be >= 1.")

    clip_grad_val = training_cfg.get("clip_grad", 1.0)
    clip_grad = float(clip_grad_val) if clip_grad_val is not None else None
    if clip_grad is not None and clip_grad <= 0:
        clip_grad = None
    ema_decay = float(training_cfg.get("ema_decay", 0.9995))
    num_epochs = int(training_cfg.get("epochs", 100))

    global_batch_size = training_cfg.get("global_batch_size", None)
    if global_batch_size is not None:
        global_batch_size = int(global_batch_size)
        assert global_batch_size % world_size == 0, "global_batch_size must be divisible by world_size"
    else:
        batch_size = int(training_cfg.get("batch_size", 16))
        global_batch_size = batch_size * world_size * grad_accum_steps

    micro_batch_size = global_batch_size // (world_size * grad_accum_steps)

    num_workers = int(training_cfg.get("num_workers", 4))
    log_interval = int(training_cfg.get("log_interval", 100))
    sample_every = int(training_cfg.get("sample_every", 2500))
    checkpoint_interval = int(training_cfg.get("checkpoint_interval", 4))
    default_seed = int(training_cfg.get("global_seed", 0))

    global_seed = args.global_seed if args.global_seed is not None else default_seed
    seed = global_seed * world_size + rank
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    experiment_dir, checkpoint_dir, logger = configure_experiment_dirs(args, rank)

    # Models
    encoder: LatentEncoder = instantiate_from_config(encoder_config).to(device)
    encoder.eval()
    encoder.requires_grad_(False)
    enc_mean = encoder.encoder_mean.to(device)
    enc_std = encoder.encoder_std.to(device)

    model: DJTModelProtocol = instantiate_from_config(model_config).to(device)
    ema_model = deepcopy(model).to(device)
    ema_model.requires_grad_(False)
    ema_model.eval()
    model.requires_grad_(True)
    # Per-example routing may leave a task head unused on any rank.
    ddp_model = DDP(model, device_ids=[device.index], broadcast_buffers=False,
                    find_unused_parameters=True)
    model = ddp_model.module
    ddp_model.train()

    perceptual = None
    if perceptual_weight > 0.0:
        perceptual = PerceptualLoss(lpips_weight=lpips_weight, convnext_weight=convnext_weight).to(device)
        perceptual.eval()

    if rank == 0:
        n_model = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Unified model trainable params: {n_model/1e6:.2f}M")
        logger.info(f"Routing: recon_prob={recon_prob}, gen_weight={gen_weight}, recon_weight={recon_weight}")
        logger.info(f"Recon losses: L1 + {perceptual_weight}*perceptual "
                    f"(LPIPS w={lpips_weight}, ConvNeXt-S w={convnext_weight}; "
                    f"GAN {'ON' if gan_enabled else 'off'})")
        logger.info(f"Batch: micro={micro_batch_size}, world={world_size}, grad_accum_steps={grad_accum_steps}")

    # Optimizer
    optimizer, optim_msg = build_optimizer([p for p in model.parameters() if p.requires_grad], training_cfg)
    scheduler = None
    sched_msg = None

    # Discriminator
    discriminator = ddp_disc = disc_optimizer = disc_scheduler = disc_aug = None
    disc_loss_fn = gen_loss_fn = last_layer = None
    disc_optim_msg = disc_sched_msg = None
    if gan_enabled:
        discriminator, disc_aug = build_discriminator(disc_cfg, device)
        # All discriminator heads receive gradients. Frozen DINO is unregistered.
        ddp_disc = DDP(discriminator, device_ids=[device.index], broadcast_buffers=False,
                       find_unused_parameters=False)
        discriminator = ddp_disc.module
        disc_loss_fn, gen_loss_fn = select_gan_losses(disc_loss_type, gen_loss_type)
        disc_params = [p for p in discriminator.parameters() if p.requires_grad]
        disc_optimizer, disc_optim_msg = build_optimizer(disc_params, disc_cfg)
        # Decoder layer for adaptive GAN weighting.
        last_layer = model.pixel_decoder.decoder_pred.weight
        if rank == 0:
            n_disc = sum(p.numel() for p in discriminator.parameters() if p.requires_grad)
            logger.info(f"GAN enabled: {disc_loss_type} D-loss, {gen_loss_type} G-loss, "
                        f"disc_weight={disc_weight}, max_d_weight={max_d_weight}; "
                        f"disc trainable params: {n_disc/1e6:.2f}M; DiffAug={disc_aug}")
            logger.info(f"GAN schedule: gen GAN loss @ epoch {gan_start_epoch}, "
                        f"disc updates @ epoch {disc_update_epoch}, disc_updates/step={disc_updates}, "
                        f"disc_fresh_recon={disc_fresh_recon}")

    scaler, autocast_kwargs = get_autocast_scaler(args)

    # Data
    stage_transform = transforms.Compose([
        transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, args.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    loader, sampler = prepare_dataloader(
        args.data_path, micro_batch_size, num_workers, rank, world_size, transform=stage_transform
    )
    loader_batches = len(loader)
    if loader_batches == 0:
        raise RuntimeError("Dataloader returned zero batches.")
    if loader_batches % grad_accum_steps != 0:
        raise ValueError("Number of loader batches must be divisible by grad_accum_steps when drop_last=True.")
    steps_per_epoch = loader_batches // grad_accum_steps
    if steps_per_epoch <= 0:
        raise ValueError("Gradient accumulation configuration yields zero optimizer steps per epoch.")

    # LR schedulers
    if training_cfg.get("scheduler"):
        scheduler, sched_msg = build_scheduler(optimizer, steps_per_epoch, training_cfg)
    if gan_enabled and disc_cfg.get("scheduler"):
        disc_scheduler, disc_sched_msg = build_scheduler(disc_optimizer, steps_per_epoch, disc_cfg)

    # Transport and sampling
    transport_params = dict(transport_cfg.get("params", {}))
    transport_params.pop("time_dist_shift", None)
    transport = create_transport(**transport_params, time_dist_shift=time_dist_shift)
    transport_sampler = Sampler(transport)
    sampler_mode = sampler_cfg.get("mode", "ODE").upper()
    sampler_params = dict(sampler_cfg.get("params", {}))
    if sampler_mode == "ODE":
        eval_sampler = transport_sampler.sample_ode(**sampler_params)
    elif sampler_mode == "SDE":
        eval_sampler = transport_sampler.sample_sde(**sampler_params)
    else:
        raise NotImplementedError(f"Invalid sampling mode {sampler_mode}.")

    # Classifier-free guidance
    guidance_cfg = to_dict(guidance_config)
    guidance_scale = float(guidance_cfg.get("scale", 1.0))
    guidance_method = str(guidance_cfg.get("method", "cfg"))
    g_t_min = float(guidance_cfg.get("t_min", 0.0))
    g_t_max = float(guidance_cfg.get("t_max", 1.0))
    use_guidance = guidance_scale > 1.0
    if use_guidance and guidance_method == "autoguidance":
        if rank == 0:
            logger.info("autoguidance needs a second model; in-training sampling/eval falls back to CFG.")
        guidance_method = "cfg"
    gen_guidance_kwargs = (dict(cfg_scale=guidance_scale, cfg_interval=(g_t_min, g_t_max))
                           if use_guidance else {})

    # Online evaluation
    eval_cfg = to_dict(eval_config)
    do_eval = len(eval_cfg) > 0
    if do_eval:
        eval_interval = int(eval_cfg.get("eval_interval", 25000))
        eval_data_path = eval_cfg.get("data_path", None)
        if eval_data_path is None:
            raise ValueError("eval.data_path is required when an `eval:` section is present.")
        eval_reference_npz = eval_cfg.get("reference_npz_path", None)
        eval_num_samples = int(eval_cfg.get("num_samples", 50000))
        eval_recon_num = int(eval_cfg.get("recon_num_samples", 50000))
        eval_samples_per_class = eval_cfg.get("samples_per_class", None)
        eval_model_too = bool(eval_cfg.get("eval_model", False))
        eval_metrics = tuple(eval_cfg.get("metrics", ("psnr", "ssim", "rfid")))
        eval_transform = transforms.Compose([
            transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, args.image_size)),
            transforms.ToTensor(),
        ])
        eval_dataset = build_image_dataset(eval_data_path, transform=eval_transform, split="validation")
        eval_gen_dataset = eval_dataset
        eval_recon_dataset = eval_dataset
        # Evaluate gFID on the first N images of every class.
        if eval_samples_per_class is not None and int(eval_samples_per_class) > 0:
            per_class = int(eval_samples_per_class)
            per_class_count = defaultdict(int)
            balanced_indices = []
            for idx, target in enumerate(eval_dataset.targets):
                if per_class_count[target] < per_class:
                    balanced_indices.append(idx)
                    per_class_count[target] += 1
            eval_gen_dataset = Subset(eval_dataset, balanced_indices)
            eval_num_samples = len(eval_gen_dataset)
            if rank == 0:
                logger.info(f"gFID subset: {per_class} samples/class over {len(per_class_count)} "
                            f"classes = {len(eval_gen_dataset)} images (class-balanced).")
        if rank == 0:
            logger.info(f"Online eval every {eval_interval} steps on {eval_data_path} "
                        f"(gen={eval_num_samples}, recon={eval_recon_num}, ref={eval_reference_npz}, "
                        f"guidance={guidance_scale}, eval_model={eval_model_too}).")

    # Resume
    start_epoch = 0
    global_step = 0
    resume_ckpt = find_resume_checkpoint(experiment_dir)
    if resume_ckpt is not None and Path(resume_ckpt).is_file():
        start_epoch, global_step = load_checkpoint(
            Path(resume_ckpt), ddp_model, ema_model, optimizer, scheduler,
            discriminator, disc_optimizer, disc_scheduler,
        )
        logger.info(f"[Rank {rank}] Resumed from {resume_ckpt} (epoch={start_epoch}, step={global_step}).")
    elif rank == 0:
        save_worktree(experiment_dir, full_cfg)

    lpips_start_step = lpips_start_epoch * steps_per_epoch
    # The discriminator scheduler counts discriminator updates after warmup.
    gan_start_step = gan_start_epoch * steps_per_epoch
    disc_update_step = disc_update_epoch * steps_per_epoch

    if rank == 0:
        logger.info(optim_msg)
        logger.info(sched_msg if sched_msg else "No LR scheduler.")
        if gan_enabled:
            logger.info(disc_optim_msg)
            logger.info(disc_sched_msg if disc_sched_msg else "No LR scheduler for discriminator.")
        logger.info(f"Training {num_epochs} epochs, micro-batch/GPU {micro_batch_size}, "
                    f"{steps_per_epoch} optimizer steps/epoch.")
        logger.info(f"Starting from epoch {start_epoch} to {num_epochs}.")

    running = defaultdict(float)
    disc_buffer = DiscriminatorBatchBuffer()
    dist.barrier()
    for epoch in range(start_epoch, num_epochs):
        ddp_model.train()
        sampler.set_epoch(epoch)
        if checkpoint_interval > 0 and epoch % checkpoint_interval == 0 and rank == 0:
            save_checkpoint(f"{checkpoint_dir}/ep-{epoch:07d}.pt", global_step, epoch,
                            ddp_model, ema_model, optimizer, scheduler,
                            discriminator, disc_optimizer, disc_scheduler)

        for step, (images, labels) in enumerate(loader):
            images = images.to(device, non_blocking=True)     # (B,3,H,W) in [0,1]
            labels = labels.to(device, non_blocking=True)
            B = images.size(0)

            use_perceptual = perceptual is not None and global_step >= lpips_start_step

            # Per-example Bernoulli routing
            is_recon = torch.rand(B, device=device) < recon_prob
            recon_idx = torch.nonzero(is_recon, as_tuple=False).squeeze(-1)
            gen_idx = torch.nonzero(~is_recon, as_tuple=False).squeeze(-1)

            # Add encoder noise before normalization for reconstruction only.
            with torch.no_grad():
                z = encoder.encode(images, noise_mask=is_recon)             # (B,C,H,W)

            # Shared backbone input: generation at sampled t, reconstruction at t=0.
            t, x0, x1 = transport.sample(z)  # x0=noise, x1=z
            t, xt, ut = transport.path_sampler.plan(t, x0, x1)
            t = t.clone()
            xt = xt.clone()
            t[is_recon] = 0.0
            xt[is_recon] = z[is_recon]
            mode_id = is_recon.long()                                   # 0=gen, 1=recon

            # Gradient accumulation
            if step % grad_accum_steps == 0:
                optimizer.zero_grad(set_to_none=True)
                disc_buffer.clear()
            is_boundary = ((step + 1) % grad_accum_steps == 0)
            # Synchronize DDP gradients once per optimizer step.
            sync_ctx = contextlib.nullcontext() if is_boundary else ddp_model.no_sync()

            # Each rank can compute the generator GAN loss independently.
            # Discriminator updates use reconstruction samples from the entire window.
            run_gan = gan_enabled and global_step >= gan_start_step and recon_idx.numel() > 0
            collect_disc = gan_enabled and global_step >= disc_update_step

            # Disable discriminator running-stat and spectral-norm updates during the G step.
            if discriminator is not None:
                discriminator.eval()
            recon = None
            imgs_r = None
            adaptive_weight = z.new_zeros(())

            with sync_ctx:
                with autocast(**autocast_kwargs):
                    outputs = ddp_model(xt, t, labels, mode_id=mode_id,
                                        gen_index=gen_idx, recon_index=recon_idx, routed=True)

                    # Flow-matching loss
                    flow_loss = z.new_zeros(())
                    if "velocity" in outputs:
                        flow_loss = ((outputs["velocity"] - ut[gen_idx]) ** 2).mean()

                    # Reconstruction loss
                    recon_branch = z.new_zeros(())
                    rec_loss = z.new_zeros(())
                    perceptual_loss = z.new_zeros(())
                    lpips_loss = z.new_zeros(())
                    convnext_loss = z.new_zeros(())
                    gan_loss = z.new_zeros(())
                    if "recon" in outputs:
                        recon = outputs["recon"] * enc_std + enc_mean   # un-normalize -> [0,1]
                        imgs_r = images[recon_idx]
                        rec_loss = (recon - imgs_r).abs().mean()
                        if use_perceptual:
                            # PerceptualLoss rescales [0,1] inputs internally.
                            perceptual_loss, lpips_loss, convnext_loss = perceptual(
                                imgs_r, recon, return_components=True)
                        recon_branch = rec_loss + perceptual_weight * perceptual_loss
                        if run_gan:
                            # Bypass discriminator DDP during generator backward.
                            fake_aug = disc_aug.aug(recon * 2.0 - 1.0)
                            logits_fake = discriminator.classify(fake_aug)
                            gan_loss = gen_loss_fn(logits_fake)

                # Compute adaptive GAN weight outside autocast, before batch averaging.
                if run_gan and "recon" in outputs:
                    adaptive_weight = calculate_adaptive_weight(
                        recon_branch, gan_loss, last_layer, max_d_weight)
                    recon_branch = recon_branch + disc_weight * adaptive_weight * gan_loss

                total_loss = (gen_weight * gen_idx.numel() * flow_loss
                              + recon_weight * recon_idx.numel() * recon_branch) / B

                total_loss = total_loss.float()
                loss_for_backward = total_loss / grad_accum_steps
                if scaler:
                    scaler.scale(loss_for_backward).backward()
                else:
                    loss_for_backward.backward()

            if collect_disc and recon is not None:
                if disc_fresh_recon:
                    disc_buffer.append(imgs_r, z[recon_idx], labels[recon_idx])
                else:
                    disc_buffer.append(imgs_r, recon)

            if rank == 0:
                running["total"] += float(total_loss.detach())
                running["flow"] += float(flow_loss.detach())
                running["recon"] += float(rec_loss.detach())
                running["perceptual"] += float(perceptual_loss.detach()) if torch.is_tensor(perceptual_loss) else 0.0
                running["lpips"] += float(lpips_loss.detach()) if torch.is_tensor(lpips_loss) else 0.0
                running["convnext"] += float(convnext_loss.detach()) if torch.is_tensor(convnext_loss) else 0.0
                if run_gan:
                    running["gan"] += float(gan_loss.detach())
                    running["disc_weight"] += float(adaptive_weight.detach())
                    running["gan_count"] += 1.0
                running["count"] += 1.0

            if not is_boundary:
                continue

            # Generator step
            if clip_grad is not None:
                if scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), clip_grad)
            if scaler:
                scaler.step(optimizer)
            else:
                optimizer.step()
            if scheduler is not None:
                scheduler.step()
            update_ema(ema_model, ddp_model.module, ema_decay)

            # Discriminator step: one full reconstruction batch per accumulation window.
            # DDP requires reconstruction samples on every rank.
            run_disc = collect_disc and disc_buffer.ready(device)
            if run_disc:
                real_src, disc_inputs, disc_labels = disc_buffer.pop()
                ddp_disc.train()
                for _ in range(disc_updates):
                    disc_optimizer.zero_grad(set_to_none=True)  # clear G-backward gradients
                    with autocast(**autocast_kwargs):
                        with torch.no_grad():
                            if disc_fresh_recon:
                                was_training = model.training
                                model.eval()
                                z_r = disc_inputs
                                s_r = model.backbone(
                                    z_r, torch.zeros(z_r.size(0), device=device),
                                    disc_labels,
                                    mode_id=torch.ones(z_r.size(0), dtype=torch.long, device=device))
                                fake_src = model.recon_head(s_r) * enc_std + enc_mean   # [0,1]
                                if was_training:
                                    model.train()
                            else:
                                fake_src = disc_inputs                                 # [0,1]
                            # Match real-image 8-bit quantization in fp32.
                            fake = (fake_src * 2.0 - 1.0).float().clamp(-1.0, 1.0)
                            fake = torch.round((fake + 1.0) * 127.5) / 127.5 - 1.0
                            real = real_src * 2.0 - 1.0                                   # [0,1] -> [-1,1]
                        fake_input = disc_aug.aug(fake)
                        real_input = disc_aug.aug(real)
                        logits_fake, logits_real = ddp_disc(fake_input, real_input)
                        d_loss = disc_loss_fn(logits_real, logits_fake)
                        accuracy = (logits_real > logits_fake).float().mean()
                    d_loss = d_loss.float()
                    if scaler:
                        scaler.scale(d_loss).backward()
                        scaler.step(disc_optimizer)
                    else:
                        d_loss.backward()
                        disc_optimizer.step()
                    if disc_scheduler is not None:
                        disc_scheduler.step()
                    if rank == 0:
                        running["disc"] += float(d_loss.detach())
                        running["logits_real"] += float(logits_real.detach().mean())
                        running["logits_fake"] += float(logits_fake.detach().mean())
                        running["disc_acc"] += float(accuracy.detach())
                        running["disc_count"] += 1.0
                ddp_disc.eval()
                del real_src, disc_inputs, disc_labels
            disc_buffer.clear()

            # Update GradScaler once, after both optimizer steps.
            if scaler:
                scaler.update()

            # Logging
            if log_interval > 0 and global_step % log_interval == 0 and rank == 0:
                cnt = max(1.0, running["count"])
                stats = {
                    "train/total": running["total"] / cnt,
                    "train/flow": running["flow"] / cnt,
                    "train/recon_l1": running["recon"] / cnt,
                    "train/perceptual": running["perceptual"] / cnt,
                    "train/lpips": running["lpips"] / cnt,
                    "train/convnext": running["convnext"] / cnt,
                    "train/lr": optimizer.param_groups[0]["lr"],
                }
                if gan_enabled:
                    gcnt = max(1.0, running["gan_count"])
                    stats["train/gan"] = running["gan"] / gcnt
                    stats["disc/weight"] = running["disc_weight"] / gcnt
                    if running["disc_count"] > 0:
                        dcnt = running["disc_count"]
                        stats["train/disc"] = running["disc"] / dcnt
                        stats["disc/logits_real"] = running["logits_real"] / dcnt
                        stats["disc/logits_fake"] = running["logits_fake"] / dcnt
                        stats["disc/accuracy"] = running["disc_acc"] / dcnt
                        stats["lr/discriminator"] = disc_optimizer.param_groups[0]["lr"]
                logger.info(f"[Epoch {epoch} | Step {global_step}] "
                            + ", ".join(f"{k}: {v:.4f}" for k, v in stats.items()))
                if args.wandb:
                    wandb_utils.log(stats, step=global_step)
                running = defaultdict(float)

            # Sample visualization
            if sample_every > 0 and global_step % sample_every == 0 and rank == 0:
                _visualize(ema_model, encoder, eval_sampler, images, labels, latent_size,
                           enc_mean, enc_std, device, autocast_kwargs, experiment_dir,
                           global_step, args.wandb,
                           use_guidance, gen_guidance_kwargs, num_classes)

            # Distributed evaluation on all ranks
            if do_eval and eval_interval > 0 and global_step > 0 and global_step % eval_interval == 0:
                from eval.distributed import (evaluate_generation_distributed,
                                          evaluate_reconstruction_distributed,
                                          build_decode_fn, build_recon_fn)
                targets = [(ema_model, "ema")]
                if eval_model_too:
                    targets.append((ddp_model.module, "model"))
                for tgt, tag in targets:
                    was_training = tgt.training
                    tgt.eval()
                    decode_fn = build_decode_fn(tgt, enc_mean, enc_std)
                    recon_fn = build_recon_fn(tgt, encoder, enc_mean, enc_std)
                    gen_model_fn = tgt.forward_with_cfg if use_guidance else tgt.forward
                    gen_stats = evaluate_generation_distributed(
                        gen_model_fn, eval_sampler, decode_fn, latent_size,
                        gen_guidance_kwargs, use_guidance, num_classes,
                        eval_gen_dataset, eval_num_samples, micro_batch_size,
                        rank, world_size, device, experiment_dir, global_step, autocast_kwargs,
                        reference_npz_path=eval_reference_npz)
                    recon_stats = evaluate_reconstruction_distributed(
                        recon_fn, eval_recon_dataset, eval_recon_num, micro_batch_size,
                        rank, world_size, device, experiment_dir, global_step, autocast_kwargs,
                        metrics_to_compute=eval_metrics, compute_lpips=False)
                    if rank == 0:
                        merged = {f"eval_{tag}/gen_{k}": v for k, v in (gen_stats or {}).items()}
                        merged.update({f"eval_{tag}/recon_{k}": v for k, v in (recon_stats or {}).items()})
                        if merged:
                            logger.info(f"[Eval {tag} | Step {global_step}] "
                                        + ", ".join(f"{k}: {v:.4f}" for k, v in merged.items()))
                            if args.wandb:
                                wandb_utils.log(merged, step=global_step)
                    if was_training:
                        tgt.train()
                ddp_model.train()
                dist.barrier()

            global_step += 1

    if rank == 0:
        save_checkpoint(f"{checkpoint_dir}/ep-last.pt", global_step, num_epochs,
                        ddp_model, ema_model, optimizer, scheduler,
                        discriminator, disc_optimizer, disc_scheduler)
    dist.barrier()
    logger.info("Done!")
    cleanup_distributed()


@torch.no_grad()
def _visualize(ema_model, encoder, eval_sampler, images, labels, latent_size,
               enc_mean, enc_std, device, autocast_kwargs, experiment_dir, global_step, use_wandb,
               use_guidance=False, guidance_kwargs=None, num_classes=1000):
    """Save a small generation grid (flow -> recon_head decode) and a reconstruction grid.
    Generation honors classifier-free guidance when use_guidance (CFG batch-double + chunk)."""
    ema_model.eval()
    guidance_kwargs = guidance_kwargs or {}
    n = min(8, images.size(0))
    y = labels[:n].long()
    out_dir = os.path.join(experiment_dir, "samples")
    os.makedirs(out_dir, exist_ok=True)

    gen_model_fn = ema_model.forward_with_cfg if use_guidance else ema_model.forward

    # Generate latents and decode with the reconstruction head.
    zs = torch.randn(n, *latent_size, device=device)
    yy = y
    if use_guidance:
        zs = torch.cat([zs, zs], dim=0)
        y_null = torch.full((n,), num_classes, device=device, dtype=y.dtype)
        yy = torch.cat([y, y_null], dim=0)
    with autocast(**autocast_kwargs):
        gen_latents = eval_sampler(zs, gen_model_fn, y=yy, **guidance_kwargs)[-1]
        if use_guidance:
            gen_latents, _ = gen_latents.chunk(2, dim=0)
        s = ema_model.backbone(gen_latents, torch.zeros(n, device=device), y,
                               mode_id=torch.ones(n, dtype=torch.long, device=device))
        gen_pix = ema_model.recon_head(s)
    gen_pix = (gen_pix * enc_std + enc_mean).clamp(0, 1).float().cpu()
    save_image(gen_pix, os.path.join(out_dir, f"gen_{global_step:07d}.png"), nrow=n)

    # Reconstruct from clean latents.
    imgs = images[:n]
    with autocast(**autocast_kwargs):
        z = encoder.encode(imgs)
        s = ema_model.backbone(z, torch.zeros(n, device=device), y,
                               mode_id=torch.ones(n, dtype=torch.long, device=device))
        rec = ema_model.recon_head(s)
    rec = (rec * enc_std + enc_mean).clamp(0, 1).float().cpu()
    recon_pair = torch.cat([imgs.cpu(), rec], dim=0)   # top row: inputs, bottom row: recons
    grid = make_grid(recon_pair, nrow=n)
    save_image(grid, os.path.join(out_dir, f"recon_{global_step:07d}.png"))
    if use_wandb:
        wandb_utils.log_image(gen_pix, step=global_step, name="samples/gen", nrow=n)
        wandb_utils.log_image(recon_pair, step=global_step, name="samples/recon", nrow=n)
    ema_model.train()


if __name__ == "__main__":
    main()
