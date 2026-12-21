"""
Combined perceptual loss (LPIPS + ConvNeXt-Small), ported from VQRAE's
``modeling/modules/perceptual_loss.py``.

The loss is a weighted average of two frozen perceptual terms:

    perceptual = (w_lpips * lpips + w_convnext * convnext) / (w_lpips + w_convnext)

* LPIPS  — the existing VGG16 LPIPS in :mod:`disc.lpips` (learned perceptual metric).
* ConvNeXt-S — MSE between the 1000-d ImageNet logits of the two images
  (torchvision ``convnext_small``, IMAGENET1K_V1), at 224x224 with ImageNet normalization.

``convnext_weight`` defaults to ``0.0``, in which case only the LPIPS branch runs and the
result is bit-for-bit identical to calling the LPIPS module directly — so configs that do
not set ``convnext_weight`` keep the previous LPIPS-only behavior.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .lpips import LPIPS

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


class PerceptualLoss(nn.Module):
    """Weighted average of an LPIPS term and a ConvNeXt-Small term.

    Inputs to :meth:`forward` are expected in ``[0, 1]`` (matching VQRAE). The ``*2-1``
    rescale that DJT's :class:`disc.lpips.LPIPS` needs is applied internally.
    """

    def __init__(self, lpips_weight: float = 1.0, convnext_weight: float = 0.0) -> None:
        super().__init__()
        self.lpips_weight = float(lpips_weight)
        self.convnext_weight = float(convnext_weight)
        if self.lpips_weight <= 0.0 and self.convnext_weight <= 0.0:
            raise ValueError(
                "PerceptualLoss requires lpips_weight > 0 or convnext_weight > 0 "
                f"(got lpips_weight={lpips_weight}, convnext_weight={convnext_weight})."
            )

        # A branch is instantiated (and, for ConvNeXt, downloaded) only if its weight > 0.
        self.lpips = LPIPS().eval() if self.lpips_weight > 0.0 else None
        self.convnext = (
            models.convnext_small(weights=models.ConvNeXt_Small_Weights.IMAGENET1K_V1).eval()
            if self.convnext_weight > 0.0
            else None
        )

        self.register_buffer("imagenet_mean", torch.tensor(_IMAGENET_MEAN)[None, :, None, None])
        self.register_buffer("imagenet_std", torch.tensor(_IMAGENET_STD)[None, :, None, None])

        for param in self.parameters():
            param.requires_grad = False

    def forward(
        self,
        input: torch.Tensor,
        target: torch.Tensor,
        return_components: bool = False,
    ):
        """Compute the combined perceptual loss.

        Args:
            input: ``(B, C, H, W)`` image, normalized to ``[0, 1]``.
            target: ``(B, C, H, W)`` image, normalized to ``[0, 1]``.
            return_components: if True, also return the raw LPIPS and ConvNeXt terms.

        Returns:
            The scalar combined loss, or ``(loss, lpips_val, convnext_val)`` when
            ``return_components`` is set.
        """
        # Frozen perceptual nets are always evaluated in eval mode.
        self.eval()
        total = input.new_zeros(())
        denom = 0.0
        lpips_val = input.new_zeros(())
        convnext_val = input.new_zeros(())

        if self.lpips is not None:
            # DJT's LPIPS expects inputs in [-1, 1]; VQRAE's did the *2-1 internally.
            lpips_val = self.lpips(input * 2.0 - 1.0, target * 2.0 - 1.0)
            total = total + self.lpips_weight * lpips_val
            denom += self.lpips_weight

        if self.convnext is not None:
            src = F.interpolate(input, size=224, mode="bilinear", align_corners=False, antialias=True)
            tgt = F.interpolate(target, size=224, mode="bilinear", align_corners=False, antialias=True)
            pred_src = self.convnext((src - self.imagenet_mean) / self.imagenet_std)
            pred_tgt = self.convnext((tgt - self.imagenet_mean) / self.imagenet_std)
            convnext_val = F.mse_loss(pred_src, pred_tgt, reduction="mean")
            total = total + self.convnext_weight * convnext_val
            denom += self.convnext_weight

        loss = total / denom
        if return_components:
            return loss, lpips_val, convnext_val
        return loss
