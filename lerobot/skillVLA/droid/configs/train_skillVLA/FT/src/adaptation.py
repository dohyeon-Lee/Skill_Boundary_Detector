"""Named DROID FT recipes, translated to the shared LIBERO freeze contract."""
from __future__ import annotations

VARIANTS = {
    'frozen_expert': {'freeze_expert': True},
    'action_suffix': {},
    'skill_route': {},
    'full_unfreeze': {'full_unfreeze': True},
    'frozen_skill_core': {'freeze_skill_core': True},
    'skill_prefix': {'train_skill_prefix_only': True},
    'bridge_head': {'train_bridge_layers_and_head': True},
}


def configure(config):
    config = dict(config)
    if config.get('stage1_component') != 'VSA':
        return config
    adaptation = dict(config.get('adaptation') or {})
    if 'variant' not in adaptation:
        return config  # Existing boolean-style frozen snapshots remain valid.
    variant = adaptation.pop('variant')
    if variant not in VARIANTS:
        raise ValueError('Select adaptation.variant before submitting DROID FT: ' + ' | '.join(VARIANTS))
    switches = {'freeze_expert', 'freeze_skill_core', 'train_skill_prefix_only',
                'train_bridge_layers_and_head', 'full_unfreeze', 'unfreeze_action_head'}
    if switches & adaptation.keys():
        raise ValueError('Use adaptation.variant alone for Expert freezing, not additional freeze switches')
    if variant == 'action_suffix' and adaptation.get('skill_flow_loss', False):
        raise ValueError('action_suffix requires skill_flow_loss=false; use skill_route to train the skill core too')
    if variant == 'skill_route' and not adaptation.get('skill_flow_loss', False):
        raise ValueError('skill_route requires skill_flow_loss=true')
    config['adaptation'] = {**adaptation, **VARIANTS[variant]}
    return config
