"""Versioned GR00T adapter contracts; missing metadata always means legacy."""
from contextlib import nullcontext
from functools import wraps

import torch

ALIGNED = "pi05_aligned_v1"


def aligned(config):
    return getattr(config, "groot_training_revision", "legacy_v0") == ALIGNED


def fp32_region(owner, device):
    return torch.autocast(device_type=device.type, enabled=False) if aligned(owner.config) else nullcontext()


def native_compute(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        if not aligned(self.config):
            return method(self, *args, **kwargs)
        device = next(self.parameters()).device
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=self.config.groot_use_bf16):
            return method(self, *args, **kwargs)
    return wrapped


def custom_compute(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        device = next(self.parameters()).device
        with fp32_region(self, device):
            return method(self, *args, **kwargs)
    return wrapped
