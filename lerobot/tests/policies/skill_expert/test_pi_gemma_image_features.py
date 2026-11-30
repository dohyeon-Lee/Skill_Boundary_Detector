"""A pi0.5 checkpoint must retain its image/language scale in the GR00T venv."""
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPooling

from lerobot.policies.pi_gemma import PaliGemmaModelWithPiGemma
from lerobot.policies.pi_gemma import PiGemmaModel, GemmaConfig


def test_text_lookup_does_not_apply_the_callers_scale_twice():
    config = GemmaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=0, num_attention_heads=2, num_key_value_heads=1,
                         head_dim=8)
    model = PiGemmaModel(config)
    assert type(model.embed_tokens) is nn.Embedding
    ids = torch.tensor([[1, 4, 8]])
    expected = torch.nn.functional.embedding(ids, model.embed_tokens.weight)
    torch.testing.assert_close(model.embed_tokens(ids), expected, rtol=0, atol=0)
    assert 'embed_tokens.weight' in model.state_dict()
    assert not any('embed_scale' in key for key in model.state_dict())


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_projected_patch_scale_is_independent_of_transformers_base(dtype):
    class Vision(nn.Module):
        def forward(self, pixels, *, return_dict, **kwargs):
            assert return_dict is True
            return BaseModelOutputWithPooling(last_hidden_state=pixels)

    model = PaliGemmaModelWithPiGemma.__new__(PaliGemmaModelWithPiGemma)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=2048))
    model.vision_tower = Vision()
    model.multi_modal_projector = nn.Linear(3, 2048).to(dtype=dtype)
    image = torch.randn(1, 4, 3, dtype=dtype, requires_grad=True)
    expected = model.multi_modal_projector(image) / math.sqrt(2048)
    output = model.get_image_features(image)
    torch.testing.assert_close(output.pooler_output, expected, rtol=0, atol=0)
    assert output.pooler_output.dtype == dtype
    # The caller's existing sqrt(width) multiplication must cancel the native
    # normalization, rather than amplify features as the v5 base method did.
    restored = output.pooler_output * math.sqrt(2048)
    torch.testing.assert_close(restored, expected * math.sqrt(2048), rtol=0, atol=0)
    output.pooler_output.float().square().mean().backward()
    assert torch.isfinite(image.grad).all() and image.grad.abs().sum() > 0
    as_tuple = model.get_image_features(image.detach(), return_dict=False)
    torch.testing.assert_close(as_tuple[1], expected, rtol=0, atol=0)
