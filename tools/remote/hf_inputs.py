#!/usr/bin/env python3
"""Prepare native training inputs from HF, then run the unchanged submit script.

Unlike the RunPod publisher, this consumer never uploads or creates repositories.
Missing inputs, inaccessible repositories and invalid recipes all stop submission.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import fnmatch
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.remote import yonsei

SHARED = Path('lerobot/skillVLA/libero/configs')


@dataclass(frozen=True)
class Requirement:
    paths: tuple[str, ...]
    reason: str


def allowed_metadata_path(path):
    """Permit artifact provenance dotfiles, while excluding other hidden inputs."""
    parts = Path(path).parts
    hidden = [p for p in parts if p.startswith('.')]
    if not hidden:
        return True
    return ((len(parts) == 4 and parts[0].startswith('outputs')
             and parts[1:3] == ('FSQ', '.contracts') and parts[3].endswith('.json')
             and hidden == ['.contracts'])
            or (len(parts) >= 3 and parts[0].startswith('dataset')
                and parts[-2:] == ('skillset', '.complete') and hidden == ['.complete']))


def portable(value, root):
    """Keep the same input namespace as the existing server transfer tools."""
    path = Path(str(value)).expanduser()
    path = path if path.is_absolute() else root / path
    relative = yonsei.asset_relative(path, root)
    if not relative.parts or '..' in relative.parts or not allowed_metadata_path(relative):
        raise ValueError('Invalid training input path: ' + str(relative))
    first = relative.parts[0]
    if first != 'models' and not first.startswith(('dataset', 'outputs')):
        raise ValueError('Unsupported HF training input: ' + str(relative))
    return relative.as_posix()


def requirement(value, reason, root):
    return Requirement((portable(value, root),), reason)


def module_at(path):
    name = 'sbd_hf_' + hashlib.sha256(str(path).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def dataset_ready(path, *, videos=True):
    """A metadata-only/partially downloaded LeRobot folder is not a dataset."""
    try:
        import pyarrow.parquet as pq
        info = json.loads((path / 'meta/info.json').read_text())
        if not (path / 'meta/stats.json').is_file():
            return False
        files = sorted((path / 'meta/episodes').rglob('*.parquet'))
        if not files:
            return False
        ids, frames, referenced = set(), 0, set()
        video_keys = [key for key, spec in info.get('features', {}).items() if spec.get('dtype') == 'video'] if videos else []
        for meta in files:
            columns = ['episode_index', 'length', 'data/chunk_index', 'data/file_index']
            columns += [f'videos/{key}/{field}' for key in video_keys for field in ('chunk_index', 'file_index')]
            for row in pq.read_table(meta, columns=columns).to_pylist():
                if row['episode_index'] in ids:
                    return False
                ids.add(row['episode_index'])
                frames += row['length']
                referenced.add(info['data_path'].format(chunk_index=row['data/chunk_index'], file_index=row['data/file_index']))
                for key in video_keys:
                    referenced.add(info['video_path'].format(video_key=key,
                        chunk_index=row[f'videos/{key}/chunk_index'], file_index=row[f'videos/{key}/file_index']))
        return (len(ids) == info['total_episodes'] and frames == info['total_frames']
                and all((path / name).is_file() and (path / name).stat().st_size > 0 for name in referenced))
    except (OSError, ValueError, KeyError, ImportError):
        return False


def model_ready(path):
    try:
        if not (path / 'config.json').is_file():
            return False
        if path.name == 'pretrained_model' and not (path / 'policy_preprocessor.json').is_file():
            return False
        if 'tokenizer' in path.name and (path / 'tokenizer.json').is_file():
            return (path / 'tokenizer_config.json').is_file()
        indexes = list(path.glob('*.safetensors.index.json')) + list(path.glob('*.bin.index.json'))
        if indexes:
            shards = {file for index in indexes for file in json.loads(index.read_text())['weight_map'].values()}
            return bool(shards) and all((path / file).is_file() and (path / file).stat().st_size > 0 for file in shards)
        return any((path / name).is_file() and (path / name).stat().st_size > 0
                   for name in ('model.safetensors', 'pytorch_model.bin'))
    except (OSError, ValueError, KeyError):
        return False


def incomplete_datasets(item, root):
    """An HF inventory can itself omit videos reached through a source symlink."""
    missing = []
    for relative in item.paths:
        path = root / relative
        if (path / 'skillvla/meta/info.json').is_file():
            if not (path / 'FSQ.pt').is_file() or not dataset_ready(path / 'skillvla'):
                missing.append(relative)
        elif (path / 'meta/info.json').is_file() and not dataset_ready(path):
            missing.append(relative)
    return missing


def native_config(script, args, root):
    sys.path.insert(0, str(root / 'lerobot/src'))
    path, resolver, _ = yonsei.config_and_resolver(script, args, yonsei.selectors(os.environ), root)
    if resolver is None or path is None or script.name != 'submit_train.sh':
        raise ValueError('HF input preparation supports SkillVLA VSA/Predictor and pi05 submit_train.sh')
    if 'train_skillVLA' not in script.parts and 'train_pi05' not in script.parts:
        raise ValueError('Unsupported training workflow: ' + str(script))
    module = module_at(resolver)
    load = getattr(module, 'load_stage1_component_config', None) or getattr(module, 'load_config', None)
    if load is None:
        raise ValueError('No native config loader for: ' + str(resolver))
    return path, load(path)


def checkpoint_requirement(selector, component, config, root):
    if not isinstance(selector, dict):
        return requirement(selector, component + ' warm start', root)
    run = str(selector.get('run', '')).strip()
    step = str(selector.get('checkpoint', 'last')).strip()
    if not run or '/' in run or '/' in step or step not in {'last'} and not step.isdigit():
        raise ValueError('Invalid warm-start checkpoint selector')
    outputs = Path(config.get('outputs_root', 'outputs_filtered'))
    if component == 'pi05':
        outputs = Path(selector.get('outputs_root', outputs))
        groups = [outputs / config.get('pi05_outputs_root', 'pi05_PT') / run]
    else:
        helper = root / SHARED / 'train_skills/src/train_skills_config.py'
        sys.path.insert(0, str(helper.parent))
        groups = module_at(helper).stage1_run_dirs(outputs, run, component)
    return Requirement(tuple(portable(p / 'checkpoints' / step / 'pretrained_model', root) for p in groups),
                       component + ' warm start')


def seed_requirements(config, script, root):
    """Read inputs before the native resolver requires their metadata to exist."""
    found = []
    data = config.get('dataset')
    if isinstance(data, dict) and data.get('source'):
        base = Path(config.get('dataset_root', 'dataset_filtered'))
        if data.get('prepare_selected'):
            # Selection/PCA identity reads frame rows and metadata, not every source video.
            for name in ('meta', 'data'):
                found.append(requirement(base / data['source'] / name, 'FT selection source', root))
            recipe = yonsei.yaml.safe_load((root / SHARED / 'train_skillVLA/build_data/train_skillVLA_config.yaml').read_text())
            found.append(requirement(Path(config['outputs_root']) / 'FSQ' / recipe['fsq_run_name'] / 'fsq_meta.json',
                                     'FT selection taxonomy identity', root))
        elif data.get('run'):
            tag = data['run'] + ('_' + data['relabeled'] if data.get('relabeled') else '')
            artifact = base / data.get('skillvla_root', 'skillvla_dataset') / data['source'] / tag
            found.append(requirement(artifact, 'SkillVLA dataset + FSQ/UV/provenance', root))
            for item in ('skillvla/meta/info.json', 'skillvla/meta/stats.json', 'FSQ.pt'):
                found.append(requirement(artifact / item, 'required SkillVLA metadata', root))
    elif 'train_pi05' in script.parts:
        phase = str(config.get('stage', 'pt')).lower()
        source = os.environ.get(phase.upper() + '_DATASET') or config.get(phase + '_dataset')
        if source:
            found.append(requirement(Path(config.get('dataset_root', 'dataset_filtered')) / source,
                                     'pi05 training dataset', root))
        if phase == 'ft' and config.get('ft_pretrained_run_name'):
            found.append(checkpoint_requirement(dict(run=config['ft_pretrained_run_name'],
                checkpoint=config.get('ft_pretrained_checkpoint', 'last'),
                outputs_root=config.get('ft_pretrained_outputs_root', config['outputs_root'])), 'pi05', config, root))

    warm = config.get('warm_start', {})
    role = config.get('stage1_component', '')
    checkpoint_key = {'VSA': 'vsa_checkpoint', 'Predictor': 'predictor_checkpoint'}.get(role)
    is_ft = 'FT' in script.parts
    if is_ft and checkpoint_key and warm.get(checkpoint_key):
        selectors = warm[checkpoint_key]
        for selector in selectors if isinstance(selectors, list) else [selectors]:
            found.append(checkpoint_requirement(selector, role, config, root))
    else:
        for key, fallback in (('pi_base', 'models/pi05_base'),
                              ('tokenizer', 'models/paligemma-3b-pt-224-tokenizer')):
            if key == 'pi_base' and 'train_pi05' in script.parts and is_ft:
                continue
            value = warm.get(key, config.get(key if key == 'pi_base' else 'pi05_tokenizer', fallback))
            if value:
                found.append(requirement(value, 'base model / tokenizer', root))
    return found


class Catalog:
    """Resolve exact paths against pinned HF revisions; never download whole repos."""
    def __init__(self, config, root, api=None, download=None):
        from huggingface_hub import HfApi, hf_hub_download
        self.api = api or HfApi()
        self.download = download or hf_hub_download
        self.root = root
        # DROID/ABC may omit the shared HF names while keeping their own data roots.
        # Inherit only the repository names, never LIBERO's dataset/sampling settings.
        defaults = {}
        if not config.get('hf_dataset_repo') or not config.get('hf_checkpoint_repo'):
            loader = runpy.run_path(str(root / SHARED / 'src/global_config_loader.py'))
            defaults = loader['load_global_config'](root / SHARED / 'global_config.yaml')
        self.dataset = os.environ.get('SBD_HF_DATASET_REPO') or config.get('hf_dataset_repo') or defaults['hf_dataset_repo']
        self.checkpoints = (os.environ.get('SBD_HF_CHECKPOINT_REPO') or config.get('hf_checkpoint_repo')
                            or defaults['hf_checkpoint_repo'])
        self.revisions, self.cache = {}, {}
        self.verified = {}
        self.models = runpy.run_path(str(root / SHARED / 'src/hf_sync.py'))['PRETRAINED_MODELS']
        self.models = {**self.models,
            'groot_n1_7_base': dict(repo='nvidia/GR00T-N1.7-3B', revision=None),
            # Same immutable revision as the DROID download provenance/README.
            'pi05_droid': dict(repo='lerobot/pi05_droid', revision='72824c0a93f00ce5bb8bedb7feb58953ba1da364')}

    def files(self, repo, kind, path, revision=None):
        key = (repo, kind, revision)
        if key not in self.revisions:
            self.revisions[key] = self.api.repo_info(repo, repo_type=kind, revision=revision).sha
        commit = self.revisions[key]
        query = (repo, kind, commit, path)
        if query not in self.cache:
            if path:
                entries = self.api.get_paths_info(repo, [path], repo_type=kind, revision=commit)
                if not entries:
                    self.cache[query] = []
                    return []
                entry = entries[0]
                entries = (self.api.list_repo_tree(repo, path_in_repo=path, recursive=True,
                    repo_type=kind, revision=commit) if not hasattr(entry, 'size') else entries)
            else:
                entries = self.api.list_repo_tree(repo, recursive=True, repo_type=kind, revision=commit)
            self.cache[query] = [dict(repo=repo, repo_type=kind, revision=commit,
                filename=e.path, size=e.size, blob=getattr(e, 'blob_id', None),
                sha256=getattr(getattr(e, 'lfs', None), 'sha256', None))
                for e in entries if hasattr(e, 'size') and allowed_metadata_path(e.path)]
        return self.cache[query]

    def resolve(self, item):
        for path in item.paths:
            kind = 'model' if path.startswith(('outputs/', 'outputs_')) else 'dataset'
            repo = self.checkpoints if kind == 'model' else self.dataset
            prefix = path
            if '/checkpoints/last/' in path:
                parent, suffix = path.split('/last/', 1)
                rows = self.files(repo, kind, parent)
                steps = [int(row['filename'][len(parent) + 1:].split('/')[0]) for row in rows
                         if row['filename'][len(parent) + 1:].split('/')[0].isdigit()]
                if not steps:
                    continue
                name = next(row['filename'][len(parent) + 1:].split('/')[0] for row in rows
                            if row['filename'][len(parent) + 1:].split('/')[0].isdigit()
                            and int(row['filename'][len(parent) + 1:].split('/')[0]) == max(steps))
                prefix = parent + '/' + name + '/' + suffix
            rows = self.files(repo, kind, prefix)
            if rows:
                return self.remember(item, [dict(row, path=row['filename']) for row in rows])
            parts = Path(path).parts
            if parts[0] == 'models' and len(parts) >= 2 and parts[1] in self.models:
                spec = self.models[parts[1]]
                rest = '/'.join(parts[2:])
                rows = self.files(spec['repo'], 'model', rest, spec['revision'])
                patterns = spec.get('files')
                return self.remember(item, [dict(row, path='models/' + parts[1] + '/' + row['filename']) for row in rows
                        if not patterns or any(fnmatch.fnmatchcase(row['filename'], pattern) for pattern in patterns)])
        return []

    def inventory(self, item):
        identity = hashlib.sha256(json.dumps(item.paths).encode()).hexdigest()
        return self.root / '.cache/hf_inputs/inventory' / (identity + '.json')

    def remember(self, item, rows):
        if rows:
            path = self.inventory(item)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(rows))
            temporary.replace(path)
        return rows

    def local_ready(self, item):
        inventory = self.inventory(item)
        if inventory.is_file():
            rows = json.loads(inventory.read_text())
            return (bool(rows) and all(self.matches(row) for row in rows)
                    and not incomplete_datasets(item, self.root))
        for relative in item.paths:
            path = self.root / relative
            if path.is_file() and path.stat().st_size > 0:
                return True
            if '/checkpoints/last/' in relative:
                if model_ready(path):
                    return True
                parent, suffix = relative.split('/last/', 1)
                steps = sorted((p for p in (self.root / parent).glob('*') if p.name.isdigit()),
                               key=lambda p: int(p.name), reverse=True)
                if steps and model_ready(steps[0] / suffix):
                    return True
                continue
            if relative.startswith('models/') or path.name == 'pretrained_model':
                if model_ready(path):
                    return True
            elif (path / 'skillvla').is_dir():
                if (path / 'FSQ.pt').is_file() and dataset_ready(path / 'skillvla'):
                    return True
            elif (path / 'meta/info.json').is_file():
                if dataset_ready(path):
                    return True
            elif path.name in ('meta', 'data') and (path.parent / 'meta/info.json').is_file():
                if dataset_ready(path.parent, videos=False):
                    return True
        return False

    def matches(self, row):
        path = self.root / row['path']
        if not path.is_file() or path.stat().st_size != row['size']:
            return False
        stat = path.stat()
        stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
                 row.get('sha256') or row.get('blob'))
        if self.verified.get(str(path)) == stamp:
            return True
        digest = hashlib.sha256() if row.get('sha256') else hashlib.sha1()
        if not row.get('sha256'):
            if not row.get('blob'):
                raise ValueError('HF did not provide a content hash: ' + row['filename'])
            digest.update(b'blob ' + str(row['size']).encode() + b'\0')
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        result = digest.hexdigest() == (row.get('sha256') or row['blob'])
        if result:
            self.verified[str(path)] = stamp
        return result

    def fetch(self, row):
        destination = self.root / portable(row['path'], self.root)
        if self.matches(row):
            return
        if destination.exists():
            raise ValueError('Local file differs from HF; preserved: ' + row['path'])
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.hf-input-', dir=destination.parent) as temporary:
            source = Path(self.download(row['repo'], filename=row['filename'], repo_type=row['repo_type'],
                revision=row['revision'], local_dir=temporary))
            verify = dict(row, path=str(source.relative_to(self.root)))
            if not self.matches(verify):
                raise ValueError('Downloaded file hash mismatch: ' + row['path'])
            os.replace(source, destination)


def error_kind(error):
    response = getattr(error, 'response', None)
    code = getattr(response, 'status_code', None)
    if code in (401, 403) or type(error).__name__ in {'GatedRepoError', 'RepositoryNotFoundError'}:
        return 'HF 접근 불가: 로그인·저장소 권한·repo 이름 확인 필요'
    if isinstance(error, OSError) and error.errno == 28:
        return '저장 공간 부족: 학습을 제출하지 않음'
    return 'HF 조회/다운로드 실패: ' + type(error).__name__


def ensure(items, catalog, *, check=False):
    """Collect every missing input in a pass instead of stopping at the first one."""
    problems, rows = [], {}
    items = list(dict.fromkeys(items))
    for item in items:
        try:
            if catalog.local_ready(item):
                continue
            matches = catalog.resolve(item)
            if not matches:
                problems.append(dict(paths=list(item.paths), reason=item.reason, status='HF에 경로 없음'))
            for row in matches:
                portable(row['path'], catalog.root)
                rows[row['path']] = row
        except Exception as error:
            problems.append(dict(paths=list(item.paths), reason=item.reason, status=error_kind(error)))
    needed = []
    for row in rows.values():
        if not catalog.matches(row):
            if (catalog.root / row['path']).exists():
                problems.append(dict(paths=[row['path']], reason='기존 파일 보존', status='로컬/HF 내용 불일치'))
            else:
                needed.append(row)
    if check:
        problems.extend(dict(paths=[row['path']], reason='HF에서 다운로드 가능', status='로컬에 없음') for row in needed)
    elif needed:
        print(f'HF 다운로드: {len(needed)} files / {sum(r["size"] for r in needed) / 2**30:.2f} GiB', flush=True)
        # Do not run out of disk halfway through a known input set.
        import shutil
        if shutil.disk_usage(catalog.root).free < sum(r['size'] for r in needed) + 1024**3:
            problems.append(dict(paths=[r['path'] for r in needed], reason='다운로드 공간 확보 필요',
                                 status='저장 공간 부족: 학습을 제출하지 않음'))
        else:
            with ThreadPoolExecutor(max_workers=8) as pool:
                for row, result in zip(needed, pool.map(lambda r: fetch_error(catalog, r), needed)):
                    if result:
                        problems.append(dict(paths=[row['path']], reason='다운로드 실패', status=result))
    if not problems:
        for item in items:
            missing = incomplete_datasets(item, catalog.root)
            if missing:
                problems.append(dict(paths=missing, reason=item.reason,
                    status='데이터셋 불완전: 메타데이터가 참조하는 data/video 또는 FSQ 파일 누락; 학습 미제출'))
    return problems


def fetch_error(catalog, row):
    try:
        catalog.fetch(row)
    except Exception as error:
        return error_kind(error)
    return None


def paths_in_error(text, root):
    """Recover metadata-dependent input paths from native FileNotFoundError messages."""
    if 'FileNotFoundError:' not in text:
        return []
    message = text.rsplit('FileNotFoundError:', 1)[1]
    paths = re.findall(r'/(?:[^\s\x27\"(),;:\[\]{}]+)', message)
    found = []
    for path in paths:
        try:
            found.append(requirement(path.rstrip('.'), 'native resolver dependency', root))
        except ValueError:
            pass
    step = re.search(r'''checkpoint ['"]([0-9]+|last)['"] not found in:''', message)
    if step and found:
        # A resolver lists alternative run groups, not permission to pull every saved step.
        return [Requirement(tuple(str(Path(item.paths[0]) / 'checkpoints' / step[1] / 'pretrained_model')
                                  for item in found), 'native warm-start checkpoint')]
    return found


def selected_requirements(config, root):
    if not config.get('dataset', {}).get('prepare_selected'):
        return []
    helper = module_at(root / SHARED / 'train_skillVLA/FT/src/selected_ft_data.py')
    spec = helper.selection_spec(config)
    return [requirement(spec['subset_dir'], 'selected FT raw episodes', root),
            requirement(Path(config['dataset_root']) / config['dataset'].get('skillvla_root', 'skillvla') /
                        spec['subset_name'] / spec['run_tag'], 'selected FT SBD/FSQ build', root)]


def fsq_dependency_requirements(path, identity, root):
    """Read a published hash-addressed index; native loading still verifies provenance."""
    data = json.loads(path.read_text())
    paths = data.get('paths')
    if (data.get('format') != 'sbd_droid_fsq_dependencies/v1'
            or data.get('fsq_sha256') != identity
            or not isinstance(paths, list) or not 1 <= len(paths) <= 100
            or not all(isinstance(p, str) for p in paths)):
        raise ValueError('Invalid DROID FSQ dependency index: ' + str(path))
    items = [requirement(p, 'original PT FSQ / SBD provenance', root) for p in paths]
    if not any(re.fullmatch(r'outputs[^/]*/FSQ/[^/]+/FSQ_epoch[0-9]+\.pt', p)
               for item in items for p in item.paths):
        raise ValueError('DROID FSQ dependency index omits original weights')
    return items


def prepare(script, args, root=ROOT, *, check=False, catalog_factory=Catalog):
    script = Path(script).absolute()
    script.relative_to(root)
    if not script.is_file():
        raise FileNotFoundError('Submit script not found: ' + str(script))
    catalog, discovered = None, set()
    for _ in range(32):
        try:
            _, config = native_config(script, args, root)
            break
        except (FileNotFoundError, ValueError) as error:
            fsq = (re.fullmatch(r'Original PT FSQ checkpoint with SHA ([0-9a-f]{64}) '
                               r'and matching training contract is missing', str(error))
                   if isinstance(error, ValueError) else None)
            if isinstance(error, ValueError) and not fsq:
                raise
            if catalog is None:
                loader = runpy.run_path(str(root / SHARED / 'src/global_config_loader.py'))
                catalog = catalog_factory(loader['load_global_config'](root / SHARED / 'global_config.yaml'), root)
            if fsq:
                index = requirement('dataset_DROID/hf_inputs/fsq_' + fsq[1] + '.json',
                                    'original PT FSQ dependency index', root)
                if index in discovered:
                    raise
                discovered.add(index)
                problems = ensure([index], catalog, check=check)
                if problems:
                    return problems
                items = fsq_dependency_requirements(root / index.paths[0], fsq[1], root)
            else:
                items = paths_in_error('FileNotFoundError: ' + str(error), root)
            unseen = [item for item in items if item not in discovered]
            if not unseen:
                raise
            discovered.update(unseen)
            problems = ensure(unseen, catalog, check=check)
            if problems:
                return problems
    else:
        raise ValueError('Native config dependency discovery did not converge')
    catalog = catalog or catalog_factory(config, root)
    problems = ensure(seed_requirements(config, script, root), catalog, check=check)
    if problems:
        return problems
    try:
        problems = ensure(selected_requirements(config, root), catalog, check=check)
    except FileNotFoundError as error:
        return [dict(paths=[], reason='FT 선택 데이터 준비에 필요한 메타데이터', status=str(error))]
    if problems:
        return problems
    attempted = set()
    for _ in range(32):
        try:
            _, settings = yonsei.resolve_settings(script, args, yonsei.selectors(os.environ), root)
        except subprocess.CalledProcessError as error:
            text = error.stderr or error.stdout or ''
            items = paths_in_error(text, root)
            unseen = [item for item in items if item not in attempted]
            if not unseen:
                # Print only the final native exception, not an embedded environment/command.
                lines = text.strip().splitlines()
                return [dict(paths=[p for item in items for p in item.paths], reason='기존 설정 검증 실패',
                             status=lines[-1] if lines else 'Native resolver failed')]
            attempted.update(unseen)
            problems = ensure(unseen, catalog, check=check)
            if problems:
                return problems
            continue
        inputs = [requirement(p, 'resolved training input', root) for p in yonsei.input_paths(settings, root)]
        return ensure(inputs, catalog, check=check)
    return [dict(paths=[], reason='의존성 반복 제한', status='학습 미제출; 설정 확인 필요')]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true', help='download and validate, without submitting')
    parser.add_argument('--check', action='store_true', help='inspect HF availability without downloading or submitting')
    parser.add_argument('script', type=Path, help='native submit_train.sh path')
    parser.add_argument('args', nargs=argparse.REMAINDER)
    options = parser.parse_args(argv)
    args = options.args[1:] if options.args[:1] == ['--'] else options.args
    if any(arg.startswith('--yonsei') or arg.startswith('--runpod') or re.fullmatch(r'--\d+', arg) for arg in args):
        parser.error('This wrapper executes on the current machine; omit remote/allocation flags')
    audit = ROOT / '.cache/hf_inputs'
    audit.mkdir(parents=True, exist_ok=True)
    report = audit / (uuid.uuid4().hex + '.json')
    try:
        with (audit / 'prepare.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            problems = prepare(options.script, args, check=options.check)
    except Exception as error:
        recovered = paths_in_error('FileNotFoundError: ' + str(error), ROOT) if isinstance(error, FileNotFoundError) else []
        problems = [dict(paths=[p for item in recovered for p in item.paths], reason='입력 준비 실패', status=error_kind(error) + ': ' +
                         (str(error) if isinstance(error, (ValueError, FileNotFoundError, ImportError)) else type(error).__name__))]
    report.write_text(json.dumps(dict(script=str(options.script), ready=not problems, problems=problems),
                                ensure_ascii=False, indent=2) + '\n')
    if problems:
        print('\n필요한 입력 준비 실패 — 학습을 제출하지 않았습니다.', file=sys.stderr)
        for problem in problems:
            print(f'\n[{problem["status"]}] {problem["reason"]}', file=sys.stderr)
            for path in problem['paths']:
                print('  ' + path, file=sys.stderr)
        print('\n목록: ' + str(report), file=sys.stderr)
        print('HF 로그인은 hf auth login, 없는 입력은 위 프로젝트 상대경로 그대로 업로드한 뒤 재실행하세요.', file=sys.stderr)
        return 2
    print('HF 입력 준비 및 기존 학습 설정 검증 완료.', flush=True)
    if options.prepare_only or options.check:
        return 0
    return subprocess.call(['bash', str(options.script.absolute()), *args], cwd=Path.cwd())


if __name__ == '__main__':
    raise SystemExit(main())
