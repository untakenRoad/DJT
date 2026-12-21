# Licensed under the MIT license.
"""Distributed generation and reconstruction evaluation for DJT."""
from __future__ import annotations

import os
import sys
from typing import Callable, Dict, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .metrics import compute_generation_metrics, compute_reconstruction_metrics
from .ref_iqa import calculate_lpips


# --------------------------------------------------------------------------------------
# DJT decode helpers
# --------------------------------------------------------------------------------------
def build_decode_fn(model, enc_mean, enc_std) -> Callable[[torch.Tensor], torch.Tensor]:
    """latents (B,C,H,W, latent-normalized space) -> pixels in [0,1]-ish, via the recon head.

    Decode = backbone(z, t=0, mode_id=1) -> recon_head -> un-normalize with the encoder
    mean/std. The class label is
    irrelevant here: the backbone forces the null class on reconstruction rows (mode_id==1).
    Output is NOT clamped; callers clamp to [0,1] as needed.
    """
    def decode(latents: torch.Tensor) -> torch.Tensor:
        n = latents.shape[0]
        y = torch.zeros(n, dtype=torch.long, device=latents.device)
        mode = torch.ones(n, dtype=torch.long, device=latents.device)
        s = model.backbone(latents, torch.zeros(n, device=latents.device), y, mode_id=mode)
        pix = model.recon_head(s)
        return pix * enc_std + enc_mean

    return decode


def build_recon_fn(model, encoder, enc_mean, enc_std) -> Callable[[torch.Tensor], torch.Tensor]:
    """images in [0,1] (B,3,H,W) -> reconstructed pixels (un-clamped). encode (clean, encoder in eval
    mode so no noise) then the DJT recon decode."""
    decode = build_decode_fn(model, enc_mean, enc_std)

    def recon(images: torch.Tensor) -> torch.Tensor:
        z = encoder.encode(images)
        return decode(z)

    return recon


def _shard_range(n_total: int, rank: int, world_size: int):
    """Contiguous [start, end) slice for this rank, balanced (the first n_total % world_size
    ranks take one extra). When n_total < world_size the first n_total ranks get one sample
    each and the rest get an empty range — handled downstream by _stack_frames / _gather_shards."""
    base = n_total // world_size
    rem = n_total % world_size
    start = rank * base + min(rank, rem)
    count = base + (1 if rank < rem else 0)
    return start, start + count


def _stack_frames(frames):
    """Stack a list of (H,W,C) uint8 frames into (K,H,W,C). Returns a 0-length 1-D placeholder
    when empty — a rank can own zero samples when num_samples < world_size, and np.stack([])
    would raise, crashing that rank before its barrier and hanging every other rank."""
    return np.stack(frames) if frames else np.empty((0,), dtype=np.uint8)


def _shard_path(temp_dir, name, global_step, rank):
    return os.path.join(temp_dir, f"{name}_{global_step:07d}_{rank:02d}.npz")


def _gather_shards(temp_dir, name, world_size, global_step, limit):
    """Load per-rank shards written by _stack_frames and concatenate only the non-empty (4-D)
    ones (empty ranks wrote a 1-D placeholder). Returns None when every shard is empty."""
    parts = []
    for r in range(world_size):
        arr = np.load(_shard_path(temp_dir, name, global_step, r))["arr_0"]
        if arr.ndim == 4 and arr.shape[0] > 0:
            parts.append(arr)
    if not parts:
        return None
    return np.concatenate(parts, axis=0)[:limit]


# --------------------------------------------------------------------------------------
# generation eval (gFID)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate_generation_distributed(
    model_fn,                 # ema_model.forward | .forward_with_cfg | .forward_with_autoguidance
    sample_fn,                # eval_sampler (Sampler.sample_ode/sample_sde return)
    decode_fn,                # latents -> pixels[0,1]-ish (build_decode_fn)
    latent_size,
    guidance_kwargs: dict,    # {} or {cfg_scale, cfg_interval, [additional_model_forward]}
    use_guidance: bool,
    num_classes: int,
    val_dataset,
    num_samples: int,
    batch_size: int,
    rank: int,
    world_size: int,
    device: torch.device,
    experiment_dir: str,
    global_step: int,
    autocast_kwargs: dict,
    metric_batch_size: int = 128,
    reference_npz_path: Optional[str] = None,
    num_workers: int = 4,
) -> Optional[Dict[str, float]]:
    """Sample ``num_samples`` class-conditional images (labels drawn from ``val_dataset``),
    decode via ``decode_fn``, and compute gFID against ``reference_npz_path`` (a .npz with
    ``mu``/``sigma``). The sampling+decode+shard+gather always runs (exercises the full path);
    the gFID number is computed only when the reference exists — otherwise a skip is logged and
    ``{}`` is returned so the caller logs nothing for FID."""
    temp_dir = os.path.join(experiment_dir, "eval_npzs")
    if rank == 0:
        print(f"\n[Eval] Unified generation sampling at step {global_step}", flush=True)
        os.makedirs(temp_dir, exist_ok=True)
    dist.barrier()

    N = min(len(val_dataset), num_samples)
    start, end = _shard_range(N, rank, world_size)
    subset = Subset(val_dataset, list(range(start, end)))
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True, drop_last=False)

    generations = []
    iterator = tqdm(loader, desc=f"[Rank {rank}] Gen", file=sys.stdout) if rank == 0 else loader
    for _, label in iterator:  # images unused at sampling time; labels condition the model
        n = label.size(0)
        z = torch.randn(n, *latent_size, device=device)
        y = label.to(device).long()
        if use_guidance:
            z = torch.cat([z, z], dim=0)
            y_null = torch.full((n,), num_classes, device=device, dtype=y.dtype)
            y = torch.cat([y, y_null], dim=0)
        model_kwargs = dict(y=y, **guidance_kwargs)
        with autocast(**autocast_kwargs):
            samples = sample_fn(z, model_fn, **model_kwargs)[-1]
            if use_guidance:
                samples, _ = samples.chunk(2, dim=0)
            samples = decode_fn(samples).clamp(0, 1)
        gen_np = samples.mul(255).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()
        generations.extend(list(gen_np))

    np.savez(_shard_path(temp_dir, "gen", global_step, rank), arr_0=_stack_frames(generations))
    dist.barrier()

    metrics: Optional[Dict[str, float]] = None
    if rank == 0:
        combined = _gather_shards(temp_dir, "gen", world_size, global_step, num_samples)
        if combined is None:
            metrics = {}
            print(f"[Eval] No generation samples produced (num_samples={num_samples}); skipping gFID.", flush=True)
        else:
            print(f"[Eval] Generation NPZ shape: {combined.shape}", flush=True)
            if reference_npz_path and os.path.exists(reference_npz_path):
                ref_stats = np.load(reference_npz_path)
                metrics = compute_generation_metrics(ref_stats, combined, device, metric_batch_size)
                print(f"[Eval] Step {global_step} generation:", flush=True)
                for k, v in metrics.items():
                    print(f"  gen/{k}: {v:.6f}", flush=True)
            else:
                metrics = {}
                print(f"[Eval] No reference_npz_path ({reference_npz_path}); skipping gFID "
                      f"(sampling+decode plumbing exercised).", flush=True)

        for r in range(world_size):
            f = _shard_path(temp_dir, "gen", global_step, r)
            if os.path.exists(f):
                os.remove(f)

    dist.barrier()
    return metrics


# --------------------------------------------------------------------------------------
# reconstruction eval (PSNR / SSIM / rFID / LPIPS on aligned pairs)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate_reconstruction_distributed(
    recon_fn,                 # images[0,1] -> recon pixels (build_recon_fn)
    val_dataset,
    num_samples: int,
    batch_size: int,
    rank: int,
    world_size: int,
    device: torch.device,
    experiment_dir: str,
    global_step: int,
    autocast_kwargs: dict,
    metric_batch_size: int = 128,
    metrics_to_compute=("psnr", "ssim", "rfid"),
    compute_lpips: bool = True,
    num_workers: int = 4,
) -> Optional[Dict[str, float]]:
    """Reconstruct ``num_samples`` val images through the DJT recon head and score the
    ALIGNED (input, recon) pairs: PSNR/SSIM/(rFID) via ``compute_reconstruction_metrics`` plus
    optional LPIPS. Both the real and recon shards are saved per rank so rank-0 metrics operate
    on index-aligned arrays."""
    temp_dir = os.path.join(experiment_dir, "eval_npzs")
    if rank == 0:
        print(f"\n[Eval] Unified reconstruction at step {global_step}", flush=True)
        os.makedirs(temp_dir, exist_ok=True)
    dist.barrier()

    N = min(len(val_dataset), num_samples)
    start, end = _shard_range(N, rank, world_size)
    subset = Subset(val_dataset, list(range(start, end)))
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True, drop_last=False)

    reals, recons = [], []
    iterator = tqdm(loader, desc=f"[Rank {rank}] Recon", file=sys.stdout) if rank == 0 else loader
    for images, _ in iterator:
        images = images.to(device, non_blocking=True)
        with autocast(**autocast_kwargs):
            recon = recon_fn(images).clamp(0, 1)
        real_np = images.mul(255).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()
        rec_np = recon.mul(255).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()
        reals.extend(list(real_np))
        recons.extend(list(rec_np))

    np.savez(_shard_path(temp_dir, "recon_real", global_step, rank), arr_0=_stack_frames(reals))
    np.savez(_shard_path(temp_dir, "recon_rec", global_step, rank), arr_0=_stack_frames(recons))
    dist.barrier()

    metrics: Optional[Dict[str, float]] = None
    if rank == 0:
        combined_real = _gather_shards(temp_dir, "recon_real", world_size, global_step, num_samples)
        combined_rec = _gather_shards(temp_dir, "recon_rec", world_size, global_step, num_samples)
        if combined_rec is None:
            metrics = {}
            print(f"[Eval] No reconstruction samples produced (num_samples={num_samples}); skipping metrics.", flush=True)
        else:
            print(f"[Eval] Reconstruction NPZ shape: {combined_rec.shape}", flush=True)
            metrics = compute_reconstruction_metrics(
                combined_real, combined_rec, device, metric_batch_size,
                metrics_to_compute=tuple(metrics_to_compute),
            )
            if compute_lpips:
                device_str = "cuda" if device.type == "cuda" else "cpu"
                metrics["lpips"] = calculate_lpips(combined_real, combined_rec, metric_batch_size, device_str)
            print(f"[Eval] Step {global_step} reconstruction:", flush=True)
            for k, v in metrics.items():
                print(f"  recon/{k}: {v:.6f}", flush=True)

        for r in range(world_size):
            for pfx in ("recon_real", "recon_rec"):
                f = _shard_path(temp_dir, pfx, global_step, r)
                if os.path.exists(f):
                    os.remove(f)

    dist.barrier()
    return metrics
