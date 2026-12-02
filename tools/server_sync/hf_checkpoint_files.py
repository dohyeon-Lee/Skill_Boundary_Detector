"""Verify complete checkpoint uploads against a pinned Hub commit."""
import hashlib


def digest(path):
    sha, git = hashlib.sha256(), hashlib.sha1()
    size = path.stat().st_size
    git.update(f'blob {size}\0'.encode())
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            sha.update(chunk)
            git.update(chunk)
    return size, sha.hexdigest(), git.hexdigest()


def verify(api, repo, checkpoint, prefix, revision):
    files = [path for path in checkpoint.rglob('*') if path.is_file() and not path.is_symlink()]
    if not files:
        raise ValueError('Cannot verify an empty checkpoint')
    expected = {prefix + '/' + path.relative_to(checkpoint).as_posix(): digest(path) for path in files}
    for start in range(0, len(expected), 500):
        names = list(expected)[start:start + 500]
        remote = {entry.path: entry for entry in api.get_paths_info(repo, paths=names, repo_type='model', revision=revision)}
        for name in names:
            size, sha, git = expected[name]
            entry = remote.get(name)
            if entry is None or entry.size != size:
                raise ValueError('HF checkpoint verification failed: ' + name)
            lfs = getattr(entry, 'lfs', None)
            if (lfs.sha256 if lfs else entry.blob_id) != (sha if lfs else git):
                raise ValueError('HF checkpoint digest mismatch: ' + name)
