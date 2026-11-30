"""Fresh 97/3 bottleneck readers in GR00T's existing cross-attention slots."""
import torch
from torch import nn


class GatedBottleneckBridge(nn.Module):
    """Share readers within one expert half, with a separate gate per cross slot.

    Queries already pass through the native time/UV AdaLN in the caller.
    Keep that normalization, self-attention, FFN and residual placement intact.
    """

    def __init__(self, width, memory_width, *, heads, slots, gate_init, allow_missing_aux=False):
        super().__init__()
        self.allow_missing_aux = allow_missing_aux
        self.general_attention = nn.MultiheadAttention(
            width, heads, kdim=memory_width, vdim=memory_width, batch_first=True)
        self.aux_attention = nn.MultiheadAttention(
            width, heads, kdim=memory_width, vdim=memory_width, batch_first=True)
        self.general_gates = nn.Parameter(torch.full((slots,), float(gate_init)))
        self.aux_gates = nn.Parameter(torch.full((slots,), float(gate_init)))

    def forward(self, query, memory, keep, slot):
        if memory.shape[1] != 100 or keep.shape != memory.shape[:2]:
            raise ValueError("The gated bridge requires 100 bottleneck tokens and their valid mask")
        aux_valid = keep[:, :3].any(-1)
        if not bool(keep[:, 3:].any(-1).all()):
            raise ValueError("The general bridge must have visible tokens")
        if not self.allow_missing_aux and not bool(aux_valid.all()):
            raise ValueError("The integrated aux bridge must have visible tokens")
        # Match pi0.5's FP32 custom attention and gate computation, even under
        # the native expert's BF16 autocast. Do not add a second query norm.
        with torch.autocast(device_type=query.device.type, enabled=False):
            q, m = query.float(), memory.float()
            general, _ = self.general_attention(
                q, m[:, 3:], m[:, 3:], key_padding_mask=~keep[:, 3:], need_weights=False)
            if bool(aux_valid.all()):
                aux, _ = self.aux_attention(
                    q, m[:, :3], m[:, :3], key_padding_mask=~keep[:, :3], need_weights=False)
            else:
                # Separate condition slots cannot read any visual aux token.
                # Skip empty reads rather than sending an all-masked softmax
                # through attention, which can produce NaNs or visual leakage.
                aux = torch.zeros_like(general)
                if bool(aux_valid.any()):
                    rows = aux_valid.nonzero().flatten()
                    values, _ = self.aux_attention(
                        q[rows], m[rows, :3], m[rows, :3],
                        key_padding_mask=~keep[rows, :3], need_weights=False)
                    aux = aux.index_copy(0, rows, values)
            update = self.general_gates[slot].tanh() * general + self.aux_gates[slot].tanh() * aux
        return update.to(query.dtype)
