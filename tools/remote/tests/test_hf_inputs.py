import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.remote import hf_inputs as m


class FakeApi:
    def __init__(self, files):
        self.files = files
        self.calls = []
        self.offline = False

    def repo_info(self, repo, **kwargs):
        if self.offline:
            raise TimeoutError('offline')
        self.calls.append(('info', repo, kwargs))
        return SimpleNamespace(sha='a' * 40)

    def entry(self, repo, name):
        data = self.files[repo][name]
        return SimpleNamespace(path=name, size=len(data), blob_id=None,
            lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()))

    def get_paths_info(self, repo, paths, **kwargs):
        names = self.files.get(repo, {})
        path = paths[0]
        if path in names:
            return [self.entry(repo, path)]
        return [SimpleNamespace(path=path)] if any(n.startswith(path + '/') for n in names) else []

    def list_repo_tree(self, repo, path_in_repo='', **kwargs):
        return [self.entry(repo, name) for name in self.files.get(repo, {})
                if not path_in_repo or name.startswith(path_in_repo + '/')]


def catalog(tmp_path, files):
    api = FakeApi(files)
    calls = []

    def download(repo, filename, local_dir, revision, **kwargs):
        assert revision == 'a' * 40
        calls.append((repo, filename))
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[repo][filename])
        return str(path)

    value = m.Catalog(dict(hf_dataset_repo='private/data', hf_checkpoint_repo='public/weights'),
                      m.ROOT, api=api, download=download)
    value.root = tmp_path
    return value, calls


def test_downloads_exact_inputs_and_reuses_verified_inputs_offline(tmp_path):
    prefix = 'dataset_filtered/example'
    wanted = {prefix + '/manifest.json': b'{}', prefix + '/video.mp4': b'video'}
    cat, calls = catalog(tmp_path, {'private/data': {**wanted, 'dataset_filtered/unrelated/huge': b'no'}})
    item = m.Requirement((prefix,), 'training dataset')
    assert m.ensure([item, item], cat) == []
    assert {p for _, p in calls} == set(wanted)
    assert not (tmp_path / 'dataset_filtered/unrelated').exists()
    cat.api.offline = True
    assert m.ensure([item], cat) == []
    assert len(calls) == 2


def test_partial_folder_is_completed_instead_of_skipped(tmp_path):
    prefix = 'models/custom'
    files = {prefix + '/config.json': b'{}', prefix + '/model.safetensors': b'weights'}
    path = tmp_path / prefix
    path.mkdir(parents=True)
    (path / 'config.json').write_bytes(b'{}')
    cat, calls = catalog(tmp_path, {'private/data': files})
    assert m.ensure([m.Requirement((prefix,), 'model')], cat) == []
    assert calls == [('private/data', prefix + '/model.safetensors')]


def test_lists_all_missing_inputs_and_does_not_hide_access_errors(tmp_path):
    cat, calls = catalog(tmp_path, {})
    items = [m.Requirement(('dataset_filtered/missing',), 'dataset'),
             m.Requirement(('outputs_filtered/skillVLA_PT/VSA/run/checkpoints/100000/pretrained_model',), 'PT')]
    errors = m.ensure(items, cat)
    assert len(errors) == 2
    assert all(e['status'] == 'HF에 경로 없음' for e in errors)
    assert calls == []
    cat.revisions.clear()
    cat.api.offline = True
    errors = m.ensure(items, cat)
    assert all('HF 조회/다운로드 실패' in e['status'] for e in errors)


def test_existing_conflicting_bytes_are_preserved(tmp_path):
    name = 'dataset_filtered/a/file'
    cat, calls = catalog(tmp_path, {'private/data': {name: b'correct'}})
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    path.write_bytes(b'changed')
    item = m.Requirement(('dataset_filtered/a',), 'dataset')
    errors = m.ensure([item], cat)
    assert errors[0]['status'] == '로컬/HF 내용 불일치'
    assert path.read_bytes() == b'changed' and calls == []


def test_failed_hash_never_publishes_a_download(tmp_path):
    name = 'dataset_filtered/a/file'
    cat, _ = catalog(tmp_path, {'private/data': {name: b'correct'}})

    def corrupt(repo, filename, local_dir, **kwargs):
        path = Path(local_dir) / 'part'
        path.write_bytes(b'broken!')
        return str(path)

    cat.download = corrupt
    errors = m.ensure([m.Requirement(('dataset_filtered/a',), 'dataset')], cat)
    assert errors and not (tmp_path / name).exists()


def test_no_space_stops_before_downloading(tmp_path, monkeypatch):
    import shutil
    cat, calls = catalog(tmp_path, {'private/data': {'dataset_filtered/a/file': b'x'}})
    monkeypatch.setattr(shutil, 'disk_usage', lambda p: SimpleNamespace(free=0))
    errors = m.ensure([m.Requirement(('dataset_filtered/a',), 'dataset')], cat)
    assert any('저장 공간 부족' in e['status'] for e in errors)
    assert calls == []


def test_upstream_tokenizer_fallback_does_not_download_model_weights(tmp_path):
    cat, calls = catalog(tmp_path, {'google/paligemma-3b-pt-224': {
        'config.json': b'{}', 'tokenizer.json': b'{}', 'tokenizer_config.json': b'{}', 'model.safetensors': b'large'}})
    item = m.Requirement(('models/paligemma-3b-pt-224-tokenizer',), 'tokenizer')
    assert m.ensure([item], cat) == []
    assert len(calls) == 3
    assert not (tmp_path / item.paths[0] / 'model.safetensors').exists()


def test_checkpoint_last_uses_greatest_step_without_downloading_old_steps(tmp_path):
    prefix = 'outputs_filtered/skillVLA_PT/VSA/run/checkpoints'
    cat, calls = catalog(tmp_path, {'public/weights': {
        prefix + '/050000/pretrained_model/config.json': b'{}',
        prefix + '/100000/pretrained_model/config.json': b'{}'}})
    item = m.Requirement((prefix + '/last/pretrained_model',), 'warm start')
    assert m.ensure([item], cat) == []
    assert len(calls) == 1 and '/100000/' in calls[0][1]


def test_check_does_not_download(tmp_path):
    cat, calls = catalog(tmp_path, {'private/data': {'dataset_filtered/a/file': b'x'}})
    errors = m.ensure([m.Requirement(('dataset_filtered/a',), 'dataset')], cat, check=True)
    assert errors[0]['reason'] == 'HF에서 다운로드 가능' and calls == []


def test_le_robot_metadata_only_copy_is_not_ready(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    root = tmp_path / 'dataset_filtered/a'
    meta = root / 'meta/episodes/chunk-000'
    meta.mkdir(parents=True)
    (root / 'meta/info.json').write_text(json.dumps(dict(total_episodes=1, total_frames=2,
        data_path='data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet',
        video_path='videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4',
        features={'image': dict(dtype='video')})))
    (root / 'meta/stats.json').write_text('{}')
    pq.write_table(pa.table({'episode_index': [0], 'length': [2], 'data/chunk_index': [0], 'data/file_index': [0],
        'videos/image/chunk_index': [0], 'videos/image/file_index': [0]}), meta / 'file-000.parquet')
    assert not m.dataset_ready(root)
    data = root / 'data/chunk-000/file-000.parquet'
    data.parent.mkdir(parents=True)
    data.write_bytes(b'frame data')
    assert m.dataset_ready(root, videos=False)
    assert not m.dataset_ready(root)
    video = root / 'videos/image/chunk-000/file-000.mp4'
    video.parent.mkdir(parents=True)
    video.write_bytes(b'video')
    assert m.dataset_ready(root)


def test_no_submission_on_missing_inputs_and_prepare_only(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'ROOT', tmp_path)
    calls = []
    monkeypatch.setattr(m.subprocess, 'call', lambda *a, **k: calls.append((a, k)) or 0)
    monkeypatch.setattr(m, 'prepare', lambda *a, **k: [dict(paths=['dataset_filtered/missing'],
        reason='dataset', status='HF에 경로 없음')])
    assert m.main(['workflow/submit_train.sh']) == 2 and calls == []
    reports = list((tmp_path / '.cache/hf_inputs').glob('*.json'))
    assert json.loads(reports[0].read_text())['ready'] is False
    monkeypatch.setattr(m, 'prepare', lambda *a, **k: [])
    assert m.main(['--prepare-only', 'workflow/submit_train.sh']) == 0 and calls == []
    assert m.main(['workflow/submit_train.sh', '--config', 'custom.yaml']) == 0
    assert calls[0][0][0][-2:] == ['--config', 'custom.yaml']


def test_native_error_parser_only_recovers_asset_paths(tmp_path):
    paths = m.paths_in_error("FileNotFoundError: Missing: " + str(tmp_path / 'models/a/config.json'), tmp_path)
    assert paths == [m.Requirement(('models/a/config.json',), 'native resolver dependency')]
    assert m.paths_in_error('ValueError: invalid model /models/a', tmp_path) == []
    assert m.paths_in_error('FileNotFoundError: /etc/passwd', tmp_path) == []


def test_missing_checkpoint_error_never_downloads_entire_run(tmp_path):
    base = 'outputs_filtered/skillVLA_PT/VSA/run'
    text = f"FileNotFoundError: warm_start.vsa_checkpoint: run 'run' checkpoint '100000' not found in: {tmp_path / base}"
    assert m.paths_in_error(text, tmp_path) == [m.Requirement(
        (base + '/checkpoints/100000/pretrained_model',), 'native warm-start checkpoint')]


def test_complete_local_model_needs_no_hf_connection(tmp_path):
    model = tmp_path / 'models/custom'
    model.mkdir(parents=True)
    (model / 'config.json').write_text('{}')
    (model / 'model.safetensors').write_bytes(b'weights')
    cat, calls = catalog(tmp_path, {})
    cat.api.offline = True
    assert m.ensure([m.Requirement(('models/custom',), 'model')], cat) == []
    assert calls == []


def test_missing_weight_shards_are_not_treated_as_ready(tmp_path):
    model = tmp_path / 'models/custom'
    model.mkdir(parents=True)
    (model / 'config.json').write_text('{}')
    (model / 'tokenizer.json').write_text('{}')
    (model / 'tokenizer_config.json').write_text('{}')
    (model / 'model.safetensors.index.json').write_text(json.dumps(dict(weight_map={'a':'part1', 'b':'part2'})))
    (model / 'part1').write_bytes(b'one')
    assert not m.model_ready(model)
    (model / 'part2').write_bytes(b'two')
    assert m.model_ready(model)


def test_checkpoint_without_preprocessor_is_not_ready(tmp_path):
    model = tmp_path / 'pretrained_model'
    model.mkdir()
    (model / 'config.json').write_text('{}')
    (model / 'model.safetensors').write_bytes(b'weights')
    assert not m.model_ready(model)
    (model / 'policy_preprocessor.json').write_text('{}')
    assert m.model_ready(model)


def test_droid_predictor_keeps_its_dataset_and_inherits_shared_hf_names(tmp_path):
    script = m.ROOT / 'lerobot/skillVLA/droid/configs/train_skillVLA/PT/Predictor/submit_train.sh'
    _, config = m.native_config(script, [], m.ROOT)
    assert config['workflow_domain'] == 'droid'
    assert config['dataset_root'] == 'dataset_DROID'
    assert config['dataset']['source'] == config['target_dataset']
    items = m.seed_requirements(config, script, m.ROOT)
    assert any('dataset_DROID/skillvla/' in p for item in items for p in item.paths)
    assert any(p == 'models/pi05_droid' for item in items for p in item.paths)
    cat = m.Catalog(config, m.ROOT, api=FakeApi({}))
    assert cat.dataset == 'Dohyeon-Lee-02/SkillVLA'
    assert cat.checkpoints == 'Dohyeon-Lee-02/SkillVLA-checkpoints'
    assert cat.models['pi05_droid']['revision'] == '72824c0a93f00ce5bb8bedb7feb58953ba1da364'


@pytest.mark.parametrize('part', ['PT/VSA', 'PT/Predictor', 'FT/VSA', 'FT/Predictor'])
def test_skillvla_inputs_come_from_native_common_config(part):
    script = m.ROOT / m.SHARED / 'train_skillVLA' / part / 'submit_train.sh'
    _, config = m.native_config(script, [], m.ROOT)
    items = m.seed_requirements(config, script, m.ROOT)
    assert any('dataset_filtered/' in path for item in items for path in item.paths)
    if 'FT/' in part:
        assert any('warm start' in item.reason for item in items)


def test_droid_fsq_bootstrap_downloads_exact_provenance_before_native_loading(tmp_path, monkeypatch):
    identity = 'b' * 64
    index = 'dataset_DROID/hf_inputs/fsq_' + identity + '.json'
    weights = 'outputs_DROID/FSQ/original/FSQ_epoch2000.pt'
    contract = 'outputs_DROID/FSQ/.contracts/original.json'
    complete = 'dataset_DROID/FSQ_dataset/source/skillset/.complete'
    paths = [weights, contract, complete]
    cat, calls = catalog(tmp_path, {
        'private/data': {index: json.dumps(dict(format='sbd_droid_fsq_dependencies/v1',
            fsq_sha256=identity, paths=paths)).encode(), complete: b''},
        'public/weights': {weights: b'exact original weights', contract: b'original training contract'}})
    script = tmp_path / 'workflow/submit_train.sh'
    script.parent.mkdir()
    script.touch()
    loader = tmp_path / m.SHARED / 'src/global_config_loader.py'
    loader.parent.mkdir(parents=True)
    loader.write_text('def load_global_config(path):\n    return {}\n')
    attempts = []

    def native(*args):
        attempts.append(True)
        if not all((tmp_path / p).is_file() for p in paths):
            raise ValueError(f'Original PT FSQ checkpoint with SHA {identity} and matching training contract is missing')
        return script, {}

    monkeypatch.setattr(m, 'native_config', native)
    monkeypatch.setattr(m, 'seed_requirements', lambda *args: [])
    monkeypatch.setattr(m, 'selected_requirements', lambda *args: [])
    monkeypatch.setattr(m.yonsei, 'resolve_settings', lambda *args: (script, {}))
    monkeypatch.setattr(m.yonsei, 'input_paths', lambda *args: [])
    assert m.prepare(script, [], tmp_path, catalog_factory=lambda *args: cat) == []
    assert len(attempts) == 2
    assert {name for _, name in calls} == {index, *paths}
    assert (tmp_path / complete).is_file()


@pytest.mark.parametrize('path', [
    'outputs_DROID/FSQ/.contracts/run.json',
    'dataset_DROID/FSQ_dataset/source/skillset/.complete'])
def test_provenance_dotfiles_are_valid_inputs(tmp_path, path):
    assert m.portable(path, tmp_path) == path


@pytest.mark.parametrize('path', [
    'outputs_DROID/FSQ/.contracts/.secret.json', 'outputs_DROID/.env',
    'dataset_DROID/a/.git/config', 'dataset_DROID/../.ssh/id_ed25519',
    'outputs_DROID/other/.contracts/run.json'])
def test_other_hidden_inputs_remain_rejected(tmp_path, path):
    with pytest.raises(ValueError):
        m.portable(path, tmp_path)


@pytest.mark.parametrize('change', [
    {'fsq_sha256': 'c' * 64}, {'paths': ['../../etc/passwd']},
    {'paths': ['models/pi05_base']}, {'format': 'unknown'}])
def test_fsq_index_validation(tmp_path, change):
    identity = 'b' * 64
    path = tmp_path / 'index.json'
    path.write_text(json.dumps(dict(format='sbd_droid_fsq_dependencies/v1',
        fsq_sha256=identity, paths=['outputs_DROID/FSQ/run/FSQ_epoch2000.pt'], **{}) | change))
    with pytest.raises(ValueError):
        m.fsq_dependency_requirements(path, identity, tmp_path)


def test_fsq_bootstrap_does_not_hide_other_native_validation_errors(tmp_path, monkeypatch):
    script = tmp_path / 'submit_train.sh'
    script.touch()
    def invalid(*args):
        raise ValueError('PT build and checkpoint disagree about their FSQ code space')
    monkeypatch.setattr(m, 'native_config', invalid)
    with pytest.raises(ValueError, match='disagree'):
        m.prepare(script, [], tmp_path)


def _one_episode_artifact(root):
    import pyarrow as pa
    import pyarrow.parquet as pq
    prefix = 'dataset_DROID/skillvla/test/run'
    dataset = root / prefix / 'skillvla'
    meta = dataset / 'meta/episodes/chunk-000'
    meta.mkdir(parents=True)
    (dataset / 'meta/info.json').write_text(json.dumps(dict(total_episodes=1, total_frames=2,
        data_path='data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet',
        video_path='videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4',
        features={'image': dict(dtype='video')})))
    (dataset / 'meta/stats.json').write_text('{}')
    pq.write_table(pa.table({'episode_index': [0], 'length': [2], 'data/chunk_index': [0],
        'data/file_index': [0], 'videos/image/chunk_index': [0], 'videos/image/file_index': [0]}),
        meta / 'file-000.parquet')
    data = dataset / 'data/chunk-000/file-000.parquet'
    data.parent.mkdir(parents=True)
    data.write_bytes(b'frames')
    (dataset.parent / 'FSQ.pt').write_bytes(b'codebook')
    return prefix, {p.relative_to(root).as_posix(): p.read_bytes()
                    for p in (root / prefix).rglob('*') if p.is_file()}


def test_incomplete_remote_dataset_cannot_pass_after_downloading_its_inventory(tmp_path):
    prefix, files = _one_episode_artifact(tmp_path / 'source')
    cat, _ = catalog(tmp_path / 'consumer', {'private/data': files})
    cat.root.mkdir()
    item = m.Requirement((prefix,), 'FT artifact')
    errors = m.ensure([item], cat)
    assert any('데이터셋 불완전' in e['status'] for e in errors)
    assert cat.inventory(item).is_file()
    # Hashing every file in an incomplete published inventory does not make it complete.
    assert cat.local_ready(item) is False
    assert m.ensure([item], cat, check=True)


def test_previously_cached_incomplete_inventory_downloads_newly_published_videos(tmp_path):
    prefix, files = _one_episode_artifact(tmp_path / 'source')
    cat, calls = catalog(tmp_path / 'consumer', {'private/data': files})
    cat.root.mkdir()
    item = m.Requirement((prefix,), 'FT artifact')
    assert m.ensure([item], cat)
    video = prefix + '/skillvla/videos/image/chunk-000/file-000.mp4'
    cat.api.files['private/data'][video] = b'referenced source video'
    cat.cache.clear()
    assert m.ensure([item], cat) == []
    assert calls[-1] == ('private/data', video)
    assert cat.local_ready(item) is True
