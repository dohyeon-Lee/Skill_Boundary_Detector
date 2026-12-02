"""Content-verified training inputs: reuse HF, upload missing bytes privately."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile


def configure_network():
    """Match the existing RunPod transfer tools, also when imported as a library."""
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
        os.environ.pop(key, None)
    if not Path(os.environ.get('SSL_CERT_FILE', '/missing')).is_file():
        for path in ('/etc/ssl/certs/ca-certificates.crt', '/etc/pki/tls/certs/ca-bundle.crt'):
            if Path(path).is_file():
                os.environ['SSL_CERT_FILE'] = path
                break


def logical_path(value, *, allow_hidden=False):
    path = PurePosixPath(value)
    if not value or path.is_absolute() or '..' in path.parts or '\\' in value:
        raise ValueError('Invalid RunPod input path')
    if not allow_hidden and any(part.startswith('.') for part in path.parts):
        raise ValueError('Hidden files are not RunPod training inputs')
    return path


def collect(inputs, root, cache):
    files = {}

    def visit(path, parents=()):
        relative = path.relative_to(root).as_posix()
        logical_path(relative)
        if path.is_dir():
            resolved = path.resolve()
            if resolved in parents:
                raise ValueError('Cyclic training input: ' + relative)
            for entry in os.scandir(path):
                if not entry.name.startswith('.') and entry.name != '__pycache__':
                    visit(Path(entry.path), (*parents, resolved))
        elif path.is_file():
            sha, git = cache.hash(path)
            files[relative] = dict(path=relative, size=path.stat().st_size, sha256=sha, git_sha1=git)
        else:
            raise FileNotFoundError('RunPod input missing: ' + relative)

    for path in inputs:
        print('Inspect training input: ' + path.relative_to(root).as_posix(), flush=True)
        visit(path)
        cache.save()
    if not files:
        raise ValueError('No training inputs resolved')
    return [files[key] for key in sorted(files)]


def prepare(root, inputs, settings):
    configure_network()
    # Reuse the pinned-reference/hash implementation already used for Pod evals.
    sys.path.insert(0, str(root / 'tools/runpod'))
    import prepare_eval as hf
    from huggingface_hub import HfApi, CommitOperationAdd

    api = HfApi()
    repo = settings['hf_dataset_repo']
    checkpoint_repo = settings['hf_checkpoint_repo']
    revision = hf.require_private(api, repo)
    cache = hf.HashCache(root / '.cache/runpod_launches/hashes.json')
    files = collect(inputs, root, cache)
    matched = hf.refs_for_files(api, root, files, repo, checkpoint_repo, revision)
    missing = [row for row in files if row['path'] not in matched]
    # A customized model/checkpoint is never implicitly published to a public repo.
    # Content-addressed private names also prevent replacing existing HF inputs.
    names = {row['path']: f"runpod_inputs/{row['sha256']}/{PurePosixPath(row['path']).name}"
             for row in missing}
    existing = {}
    for start in range(0, len(missing), 500):
        group = missing[start:start + 500]
        existing.update({entry.path: entry for entry in api.get_paths_info(
            repo, paths=[names[row['path']] for row in group], repo_type='dataset', revision=revision)})
    upload = list({names[row['path']]: row for row in missing
                   if not hf.same(existing.get(names[row['path']]), row)}.values())
    print(f"HF inputs: {len(files)} files, {sum(row['size'] for row in files) / 2**30:.2f} GiB; "
          f"new private uploads: {len(upload)}", flush=True)
    for start in range(0, len(upload), 50):
        group = upload[start:start + 50]
        result = api.create_commit(repo_id=repo, repo_type='dataset',
            commit_message='Prepare content-addressed RunPod training inputs',
            operations=[CommitOperationAdd(path_in_repo=names[row['path']], path_or_fileobj=root / row['path'])
                        for row in group])
        revision = result.oid
    # Pin and verify all private refs after upload, before renting any GPU.
    for start in range(0, len(missing), 500):
        group = missing[start:start + 500]
        entries = {entry.path: entry for entry in api.get_paths_info(
            repo, paths=[names[row['path']] for row in group], repo_type='dataset', revision=revision)}
        for row in group:
            name = names[row['path']]
            if not hf.same(entries.get(name), row):
                raise ValueError('HF input verification failed: ' + row['path'])
            matched[row['path']] = dict(repo=repo, repo_type='dataset', revision=revision, filename=name)
    cache.save()
    return [dict(path=row['path'], size=row['size'], sha256=row['sha256'], hf=matched[row['path']])
            for row in files]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def consume(root, files):
    from huggingface_hub import hf_hub_download
    root = Path(root)

    def one(row):
        relative = logical_path(row['path'])
        if not re.fullmatch(r'[a-f0-9]{64}', row['sha256']) or type(row['size']) is not int or row['size'] < 0:
            raise ValueError('Invalid input digest/size')
        destination = root / str(relative)
        if destination.is_file() and destination.stat().st_size == row['size'] and sha256(destination) == row['sha256']:
            return
        source = row['hf']
        if source['repo_type'] not in {'model', 'dataset'} or not re.fullmatch(r'[a-f0-9]{40}', source['revision']):
            raise ValueError('HF input must use an immutable commit')
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Move out of local_dir, avoiding a second full cache copy on the Pod disk.
        with tempfile.TemporaryDirectory(prefix='.runpod-input-', dir=destination.parent) as temporary:
            downloaded = Path(hf_hub_download(source['repo'], filename=source['filename'],
                repo_type=source['repo_type'], revision=source['revision'], local_dir=temporary))
            if downloaded.stat().st_size != row['size'] or sha256(downloaded) != row['sha256']:
                raise ValueError('Downloaded input hash mismatch: ' + row['path'])
            os.replace(downloaded, destination)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(one, files):
            pass
    print(f"Verified {len(files)} training input files", flush=True)


if __name__ == '__main__':
    manifest = json.loads(Path(sys.argv[1]).read_text())
    consume(manifest['project'], manifest['inputs'])
