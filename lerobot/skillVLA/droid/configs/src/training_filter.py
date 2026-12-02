"""Read-only DROID training adapters for the common stage switches."""
from pathlib import Path
import json
import runpy

import numpy as np

_core = runpy.run_path(str(Path(__file__).with_name('idle_filter.py')))
TrainingIdleFilter = _core['TrainingIdleFilter']


def raw_episode_mask(root, episode):
    """Compute on original H5 commands, then map to converted frame indices."""
    import h5py
    root = Path(root)
    info = json.loads((root / 'meta/info.json').read_text()) if (root / 'meta/info.json').is_file() else {}
    if info.get('droid', {}).get('pause_filter'):
        # Compute the original rule before time compression, then select the
        # surviving original frames. Do not treat a removed pause as motion.
        import hashlib
        contract = info['droid']['pause_filter']
        parent = Path(contract['source'])
        # A collected dataset keeps its original remote provenance. Relocate
        # only to a sibling with the exact original manifest, never by name alone.
        if not (parent / 'conversion_manifest.json').is_file():
            parent = root.resolve().parent / parent.name
        manifest = parent / 'conversion_manifest.json'
        if not manifest.is_file() or hashlib.sha256(manifest.read_bytes()).hexdigest() != contract['source_manifest_sha256']:
            raise ValueError('Original converted source is required to prepare the filtered idle mask')
        original = raw_episode_mask(parent, episode)
        with np.load(root / info['droid']['geometry_path'].format(episode_index=int(episode)), allow_pickle=False) as geometry:
            indices = _core['_frame_indices'](geometry['source_frame_index'], len(original))
        return original[indices]
    if info.get('droid', {}).get('derived_joint_velocity_available'):
        # Realworld imports retain every original control frame, so the same
        # non-idle rule can use the explicitly derived controller commands.
        import pyarrow.parquet as pq
        parts = sorted((root / 'meta/episodes').rglob('*.parquet'))
        record = next(row for part in parts for row in pq.read_table(part).to_pylist()
                      if int(row['episode_index']) == int(episode))
        path = root / info['data_path'].format(chunk_index=int(record['data/chunk_index']),
                                             file_index=int(record['data/file_index']))
        data = pq.read_table(path, columns=['episode_index', 'source.frame_index', 'derived.action.joint_velocity'])
        ids = np.asarray(data['episode_index'].to_pylist()).reshape(-1)
        select = ids == int(episode)
        indices = np.asarray(data['source.frame_index'].to_pylist()).reshape(-1)[select]
        if not np.array_equal(indices, np.arange(int(record['length']))):
            raise ValueError('Realworld idle filtering requires preserved dense original control frames')
        velocity = np.asarray(data['derived.action.joint_velocity'].to_pylist(), dtype=np.float32)[select]
        return _core['nonidle_start_mask'](velocity)
    provenance = json.loads((root / f'meta/droid/episodes/{int(episode):06d}.json').read_text())
    source = Path(provenance['directory']) / 'trajectory.h5'
    if not source.is_file():
        raise FileNotFoundError(f'Exact DROID idle filtering needs original commands: {source}')
    with h5py.File(source, 'r') as stream:
        mask = _core['nonidle_start_mask'](np.asarray(stream['action/joint_velocity']))
    geometry = root / f'meta/droid/episodes/{int(episode):06d}.npz'
    with np.load(geometry) as value:
        indices = _core['_frame_indices'](value['source_frame_index'], len(mask))
    return mask[indices]


def dataset_mask(dataset, config, stage):
    selector = TrainingIdleFilter(config, stage)
    if not selector.enabled:
        return np.ones(len(dataset), dtype=bool)
    table = dataset.hf_dataset
    columns = ['episode_index', 'frame_index']
    if stage.endswith('_TERM'):
        columns += ['skill_ds', 'skill_de']
    rows = table.select_columns(columns).with_format('numpy')[:]
    keep = np.zeros(len(dataset), dtype=bool)
    cached = None
    info = getattr(getattr(dataset, 'meta', None), 'info', {})
    if config.get('nonidle_cache_path') or info.get('droid_nonidle_path'):
        import hashlib
        path = (Path(config['nonidle_cache_path']) if config.get('nonidle_cache_path')
                else Path(dataset.root).parent / info['droid_nonidle_path'])
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != config.get('nonidle_cache_sha256', info.get('droid_nonidle_sha256')):
            raise ValueError('DROID portable idle mask SHA256 differs from the build contract')
        with np.load(path, allow_pickle=False) as archive:
            cached = {int(ep): archive['keep'][archive['episode_id'] == ep]
                for ep in np.unique(archive['episode_id'])}
            for ep, mask in cached.items():
                indices = archive['frame_index'][archive['episode_id'] == ep]
                if not np.array_equal(indices, np.arange(len(mask))) or mask.dtype != np.bool_:
                    raise ValueError('Invalid DROID portable idle frame mapping')
    for episode in np.unique(rows['episode_index']):
        selected = np.flatnonzero(rows['episode_index'] == episode)
        mask = cached[int(episode)] if cached is not None else raw_episode_mask(dataset.root, int(episode))
        keep[selected] = mask[rows['frame_index'][selected].astype(np.int64)]
    if stage.endswith('_TERM'):
        keep |= _core['termination_protection_mask'](
            rows['skill_ds'], rows['skill_de'],
            post_end_steps=int(getattr(dataset, '_terminator_post_end_steps', 0)))
    return keep


def apply_frame_sampler(dataset, settings, sampler, *, grouped=False, batch_sampler=None):
    """Called after the common trainer has selected tail/transition sampling."""
    stage = settings['stage']
    selector = TrainingIdleFilter(settings, stage)
    if not selector.enabled:
        return sampler
    if grouped:
        if batch_sampler is not None and hasattr(batch_sampler, 'set_observation_mask'):
            mask = dataset_mask(dataset, settings, stage)
            before = batch_sampler.num_occurrences
            batch_sampler.set_observation_mask(mask)
            print(f'DROID idle filter {stage}: {batch_sampler.num_occurrences}/{before} '
                  'skill occurrences have eligible jittered observations', flush=True)
            return sampler
        raise ValueError('DROID idle filtering must be applied to final observations inside grouped/recurrent sampling')
    mask = dataset_mask(dataset, settings, stage)
    if sampler is not None and not hasattr(sampler, 'indices'):
        raise ValueError('DROID idle filtering requires explicit candidate indices from the existing sampler')
    candidates = None if sampler is None else sampler.indices
    weights = getattr(sampler, 'weights', None)
    if hasattr(weights, 'numpy'):
        weights = weights.numpy()
    result = selector.sampler(mask, candidates=candidates, weights=weights)
    print(f'DROID idle filter {stage}: {len(result)} eligible starts / {len(dataset)} frames', flush=True)
    return result


def fsq_skill_mask(root, metadata, config):
    """Keep all trajectories available for validation/encoding; select training IDs only."""
    selector = TrainingIdleFilter(config, 'FSQ')
    keep = np.ones(len(metadata), dtype=bool)
    if not selector.enabled:
        return keep
    by_episode = {}
    for index, item in enumerate(metadata):
        by_episode.setdefault(int(item['episode_id']), []).append((index, item))
    for episode, skills in by_episode.items():
        mask = raw_episode_mask(root, episode)
        for index, item in skills:
            start, end = int(item['frame_start']), int(item['frame_end'])
            if not 0 <= start < end <= len(mask):
                raise ValueError(f'Skill exceeds DROID episode: {item}')
            keep[index] = mask[start:end].any()
    return keep
