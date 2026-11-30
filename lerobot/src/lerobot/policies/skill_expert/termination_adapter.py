"""Portable, fingerprinted Term-only weights over one immutable VSA base."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

PREFIX = 'model.vlm_termination_bottleneck.'
MANIFEST = 'termination_adapter.json'
ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'lerobot/src/lerobot').is_dir())


def portable_base(path: Path) -> str:
    try:
        return Path(path).absolute().relative_to(ROOT).as_posix()
    except ValueError:
        raise ValueError('The fixed VSA must be inside the portable project layout: ' + str(path)) from None


def resolve_base(reference: str, *, root: Path = ROOT) -> Path:
    path = Path(reference)
    if not reference or '..' in path.parts:
        raise ValueError('Invalid fixed-VSA reference')
    if not path.is_absolute():
        path = root / path
    elif not path.is_dir():
        # Older absolute references can be relocated to another server.
        markers = [i for i, part in enumerate(path.parts) if part.startswith('outputs')]
        if markers:
            path = root / Path(*path.parts[markers[0]:])
    if not (path / 'config.json').is_file() or not (path / 'model.safetensors').is_file():
        raise FileNotFoundError('The fixed VSA required by this Term checkpoint is missing: ' + str(path))
    base = json.loads((path / 'config.json').read_text())
    if base.get('termination_base_checkpoint'):
        raise ValueError('A Term adapter must reference the original full VSA, never another adapter.')
    return path


def base_fingerprint(path: Path) -> str:
    """Hash the base once per unchanged file; concurrent eval workers reuse it.

    Size, inode, device, mtime AND ctime bind cached hashes to the actual file.
    Replacing/editing the base invalidates the cache. Cache files contain no
    weights and can be removed without affecting a checkpoint.
    """
    weights = Path(path) / 'model.safetensors'
    stat = weights.stat()
    identity = [str(weights.resolve()), stat.st_dev, stat.st_ino, stat.st_size,
                stat.st_mtime_ns, stat.st_ctime_ns]
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    cache = ROOT / '.cache/termination_base_hashes' / (key + '.json')
    if cache.is_file():
        try:
            saved = json.loads(cache.read_text())
            if saved['identity'] == identity and len(saved['sha256']) == 64:
                return saved['sha256']
        except (OSError, ValueError, KeyError, TypeError):
            pass
    digest = hashlib.sha256()
    with weights.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    after = weights.stat()
    if (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) != tuple(identity[1:]):
        raise RuntimeError('The fixed VSA changed while its weights were being verified.')
    result = digest.hexdigest()
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(f'.{os.getpid()}.tmp')
        temporary.write_text(json.dumps({'identity': identity, 'sha256': result}))
        temporary.replace(cache)
    except OSError:
        # Read-only caches do not prevent loading a valid model.
        pass
    return result


def verify_base(reference: str, expected: str = '') -> tuple[Path, str]:
    base = resolve_base(reference)
    actual = base_fingerprint(base)
    if expected and actual != expected:
        raise ValueError('The fixed VSA weights do not match this Term checkpoint (SHA256 mismatch).')
    return base, actual


def save_adapter(policy, directory: Path):
    from safetensors.torch import save_file
    config = policy.config
    _, digest = verify_base(config.termination_base_checkpoint, config.termination_base_sha256)
    config.termination_base_sha256 = digest
    trainable = [name for name, p in policy.named_parameters() if p.requires_grad and not name.startswith(PREFIX)]
    if trainable:
        raise ValueError('Refusing a compact save with trainable VSA parameters: ' + str(trainable[:5]))
    # Do not call the full policy state_dict: even the serialization traversal
    # only visits the private branch, so no VSA copies reach disk or host RAM.
    state = {PREFIX + name: value.detach().cpu().contiguous()
             for name, value in policy.model.vlm_termination_bottleneck.state_dict().items()}
    if not state:
        raise ValueError('No Term tensors to save')
    config._save_pretrained(directory)
    save_file(state, str(directory / 'model.safetensors'), metadata={'format': 'pt', 'component': 'termination'})
    (directory / MANIFEST).write_text(json.dumps({
        'version': 1, 'base_checkpoint': config.termination_base_checkpoint,
        'base_sha256': digest, 'tensor_prefix': PREFIX,
        'tensor_shapes': {name: list(value.shape) for name, value in state.items()},
    }, indent=2))


def load_adapter(directory: Path, raw: dict, config):
    from safetensors.torch import load_file
    manifest = json.loads((directory / MANIFEST).read_text())
    if manifest.get('version') != 1 or manifest.get('tensor_prefix') != PREFIX:
        raise ValueError('Unsupported Term adapter format')
    if manifest['base_checkpoint'] != raw.get('termination_base_checkpoint'):
        raise ValueError('Term manifest/config disagree about the fixed VSA')
    if manifest['base_sha256'] != raw.get('termination_base_sha256'):
        raise ValueError('Term manifest/config disagree about the VSA fingerprint')
    if config.termination_base_checkpoint != manifest['base_checkpoint']:
        raise ValueError('Cannot replace the fixed VSA of a saved Term adapter')
    if config.termination_base_sha256 and config.termination_base_sha256 != manifest['base_sha256']:
        raise ValueError('Requested VSA fingerprint differs from the saved Term adapter')
    base, digest = verify_base(manifest['base_checkpoint'], manifest['base_sha256'])
    state = load_file(str(directory / 'model.safetensors'), device='cpu')
    if not state or any(not name.startswith(PREFIX) for name in state):
        raise ValueError('A compact Term checkpoint contains non-Term tensors')
    if {name: list(value.shape) for name, value in state.items()} != manifest.get('tensor_shapes'):
        raise ValueError('The Term adapter is incomplete or its tensor shapes have changed')
    config.termination_base_sha256 = digest
    return base, state


def complete_adapter(directory: Path, config: dict) -> bool:
    """Cheap header-only gate before retention may delete older recovery saves."""
    from safetensors import SafetensorError, safe_open
    try:
        manifest = json.loads((directory / MANIFEST).read_text())
        if (manifest['version'] != 1 or manifest['tensor_prefix'] != PREFIX
                or manifest['base_checkpoint'] != config['termination_base_checkpoint']
                or manifest['base_sha256'] != config['termination_base_sha256']):
            return False
        resolve_base(manifest['base_checkpoint'])
        with safe_open(str(directory / 'model.safetensors'), framework='pt', device='cpu') as tensors:
            shapes = {name: list(tensors.get_slice(name).get_shape()) for name in tensors.keys()}
        return bool(shapes) and all(name.startswith(PREFIX) for name in shapes) and shapes == manifest['tensor_shapes']
    except (OSError, ValueError, KeyError, TypeError, SafetensorError):
        return False
