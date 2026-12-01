"""Read-only, revision-pinned HF folder downloads with checksums and resume.

Use the existing HF login. Direct HTTPS avoids inherited localhost proxy
tunnels, matching the lab's sync_server_ui.sh launcher; TLS remains enabled.
"""
from concurrent.futures import ThreadPoolExecutor
import errno
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
from urllib.parse import quote

import requests
from huggingface_hub import get_token


def safe_child(root, relative):
    root = Path(root).resolve()
    value = Path(relative)
    if value.is_absolute() or '..' in value.parts or not value.parts:
        raise ValueError(f'Unsafe HF source path: {relative}')
    result = (root / value).resolve()
    if not result.is_relative_to(root):
        raise ValueError(f'HF source path escapes destination: {relative}')
    return result


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def verified_file(path, entry):
    if not path.is_file() or path.stat().st_size != entry['size']:
        return False
    algorithm = 'sha256' if entry.get('lfs') else 'sha1'
    digest = hashlib.new(algorithm)
    if algorithm == 'sha1':
        digest.update(f'blob {entry["size"]}\0'.encode())
    with path.open('rb') as stream:
        while block := stream.read(2**20):
            digest.update(block)
    expected = entry['lfs']['oid'] if entry.get('lfs') else entry['oid']
    return digest.hexdigest() == expected


class HubSource:
    def __init__(self, spec):
        from huggingface_hub.utils import validate_repo_id
        validate_repo_id(spec['repo'])
        self.repo = spec['repo']
        self.prefix = str(spec['path']).strip('/')
        safe_child(Path('/source'), self.prefix)
        self.revision = spec.get('revision', 'main')

    def session(self):
        session = requests.Session()
        session.trust_env = False
        if token := get_token():
            session.headers['Authorization'] = 'Bearer ' + token
        return session

    def inspect(self, revision=None):
        with self.session() as session:
            url = f'https://huggingface.co/api/datasets/{self.repo}/revision/{quote(revision or self.revision, safe="")}'
            response = session.get(url, timeout=(15, 45)); response.raise_for_status()
            sha = response.json()['sha']
            url = f'https://huggingface.co/api/datasets/{self.repo}/tree/{sha}/{quote(self.prefix, safe="/")}'
            entries = []
            params = {'recursive': 'true', 'limit': 1000}
            while url:
                if not url.startswith('https://huggingface.co/'):
                    raise ValueError('Unexpected HF pagination origin')
                response = session.get(url, params=params, timeout=(15, 45)); response.raise_for_status()
                for entry in response.json():
                    if entry['type'] != 'file':
                        continue
                    if not entry['path'].startswith(self.prefix + '/'):
                        raise ValueError('HF tree entry lies outside the requested folder')
                    entry['relative_path'] = entry['path'][len(self.prefix) + 1:]
                    safe_child(Path('/source'), entry['relative_path'])
                    entries.append(entry)
                url = response.links.get('next', {}).get('url')
                params = None
        if not entries or len({entry['relative_path'] for entry in entries}) != len(entries):
            raise ValueError('HF source folder is empty or has duplicate files')
        return {'repo': self.repo, 'path': self.prefix, 'requested_revision': self.revision,
                'revision': sha, 'files': sorted(entries, key=lambda item: item['path'])}

    def download_file(self, root, revision, entry):
        target = safe_child(root, entry['relative_path'])
        if target.exists():
            if not verified_file(target, entry):
                raise FileExistsError(f'Existing source differs from pinned HF bytes: {target}')
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + '.hf-partial')
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > entry['size']:
            raise ValueError(f'Oversized partial HF file; preserve and inspect: {partial}')
        if entry['size'] == 0:
            partial.touch(exist_ok=True)
        if offset < entry['size']:
            url = f'https://huggingface.co/datasets/{self.repo}/resolve/{revision}/{quote(entry["path"], safe="/")}'
            with self.session() as session:
                headers = {'Range': f'bytes={offset}-'} if offset else {}
                with session.get(url, headers=headers, stream=True, timeout=(15, 90)) as response:
                    response.raise_for_status()
                    if response.status_code == 206:
                        expected = f'bytes {offset}-{entry["size"] - 1}/{entry["size"]}'
                        if response.headers.get('Content-Range') != expected:
                            raise ValueError('HF range response differs from the requested partial file')
                    elif response.status_code != 200:
                        raise ValueError('Unexpected HF download response')
                    mode = 'ab' if response.status_code == 206 else 'wb'
                    with partial.open(mode) as stream:
                        for block in response.iter_content(2**20):
                            stream.write(block)
        if not verified_file(partial, entry):
            raise ValueError(f'HF file failed size/checksum verification: {partial}')
        partial.replace(target)
        print(f'HF file verified: {entry["relative_path"]} ({entry["size"]} bytes)', flush=True)

    def download(self, root, workers=4):
        root = Path(root).resolve()
        root.parent.mkdir(parents=True, exist_ok=True)
        with root.with_name('.' + root.name + '.hf-download.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            request = root / '.hf_download_request.json'
            saved = json.loads(request.read_text()) if request.exists() else None
            if saved and any(saved[key] != value for key, value in
                             [('repo', self.repo), ('path', self.prefix), ('requested_revision', self.revision)]):
                raise FileExistsError('Download destination belongs to a different HF source')
            manifest = self.inspect(saved['revision'] if saved else None)
            needed = sum(max(0, entry['size'] - (safe_child(root, entry['relative_path']).stat().st_size
                         if safe_child(root, entry['relative_path']).is_file() else 0)) for entry in manifest['files'])
            if shutil.disk_usage(root.parent).free < needed + 256 * 2**20:
                raise OSError(errno.ENOSPC, 'Insufficient space for HF source; no download was started')
            root.mkdir(exist_ok=True)
            atomic_json(request, {key: manifest[key] for key in ['repo', 'path', 'requested_revision', 'revision']})
            print(f'HF download: {len(manifest["files"])} files / '
                  f'{sum(entry["size"] for entry in manifest["files"])} bytes; '
                  'verified existing files are reused and partials resumed.', flush=True)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(lambda entry: self.download_file(root, manifest['revision'], entry), manifest['files']))
            atomic_json(root / 'hf_download_manifest.json', {**manifest, 'verified': True})
            return manifest
