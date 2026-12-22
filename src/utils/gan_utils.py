"""Detached reconstruction batches for discriminator updates after accumulation."""

import torch
import torch.distributed as dist


class DiscriminatorBatchBuffer:
    def __init__(self):
        self.clear()

    def clear(self):
        self.reals = []
        self.inputs = []
        self.labels = []

    def append(self, real, fake_or_latent, labels=None):
        if real.size(0) == 0:
            return
        self.reals.append(real.detach())
        self.inputs.append(fake_or_latent.detach())
        if labels is not None:
            self.labels.append(labels.detach())

    def ready(self, device):
        """Keep the existing all-ranks gate, but apply it to the whole window."""
        has_samples = bool(self.reals)
        if dist.is_initialized() and dist.get_world_size() > 1:
            flag = torch.tensor(int(has_samples), device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            has_samples = bool(flag.item())
        return has_samples

    def pop(self):
        # One discriminator forward preserves full-batch normalization and spectral
        # norm updates; averaging micro-batch means would overweight smaller batches.
        real = torch.cat(self.reals)
        inputs = torch.cat(self.inputs)
        labels = torch.cat(self.labels) if self.labels else None
        self.clear()
        return real, inputs, labels
