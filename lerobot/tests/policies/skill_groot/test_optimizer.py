"""GR00T's parameter grouping must perform the same AdamW decay as native N1.7."""
import torch
from torch import nn

from lerobot.policies.skill_groot.optimizer import native_parameter_groups


def test_native_groups_decay_weights_but_not_bias_or_normalization():
    model = nn.ModuleDict({'projection': nn.Linear(3, 3), 'norm': nn.LayerNorm(3),
                          'frozen': nn.Linear(3, 3)})
    model['frozen'].requires_grad_(False)
    for parameter in model.parameters():
        parameter.data.fill_(1)
    groups = native_parameter_groups(model)
    grouped = [p for group in groups for p in group['params']]
    assert len(grouped) == len({id(p) for p in grouped})
    assert {id(p) for p in grouped} == {id(p) for p in model.parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(groups, lr=.1, weight_decay=.01)
    for p in grouped:
        p.grad = torch.zeros_like(p)
    optimizer.step()
    torch.testing.assert_close(model['projection'].weight, torch.full((3, 3), .999))
    for name, p in model.named_parameters():
        if name != 'projection.weight':
            torch.testing.assert_close(p, torch.ones_like(p))
