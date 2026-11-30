"""The pinned general GR00T N1.7 decay/no-decay grouping contract."""
import torch
from transformers.trainer_pt_utils import get_parameter_names


def native_parameter_groups(model):
    forbidden = [r"bias", r"layernorm", r"rmsnorm", r"(?:^|\.)norm(?:$|\.)", r"_norm(?:$|\.)"]
    decay = set(get_parameter_names(model, [torch.nn.LayerNorm], forbidden))
    groups = []
    for use_decay in (True, False):
        params = [parameter for name, parameter in model.named_parameters()
                  if parameter.requires_grad and (name in decay) == use_decay]
        if params:
            group = {"params": params, "group_name": "groot_decay" if use_decay else "groot_no_decay"}
            if not use_decay:
                group["weight_decay"] = 0.0
            groups.append(group)
    return groups
