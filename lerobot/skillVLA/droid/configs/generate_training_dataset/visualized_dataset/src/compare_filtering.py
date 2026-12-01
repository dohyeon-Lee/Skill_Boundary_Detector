"""Compare original and one or more pause-filtered datasets without re-encoding."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import quote

import pyarrow.parquet as pq
import yaml

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / 'lerobot/src/lerobot').is_dir())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def episode_rows(root):
    rows = [row for path in sorted((root / 'meta/episodes').rglob('*.parquet'))
            for row in pq.read_table(path).to_pylist()]
    result = {int(row['episode_index']): row for row in rows}
    if not result or len(result) != len(rows):
        raise ValueError('Missing/duplicate episode metadata')
    return result


def build(original, filtered, output):
    if isinstance(filtered, (str, Path)):
        filtered = [filtered]
    roots = [Path(p).resolve() for p in [original, *filtered]]
    output = Path(output).resolve()
    if len(roots) < 2 or len(set(roots)) != len(roots):
        raise ValueError('Select an original and distinct filtered datasets')
    infos = [json.loads((root / 'meta/info.json').read_text()) for root in roots]
    manifests = [json.loads((root / 'conversion_manifest.json').read_text()) for root in roots]
    rows = [episode_rows(root) for root in roots]
    reports = [json.loads((root / 'filtering_report.json').read_text()) for root in roots[1:]]
    source_sha = digest(roots[0] / 'conversion_manifest.json')
    cameras = [k for k, v in infos[0]['features'].items() if v['dtype'] == 'video']
    ids = sorted(rows[0])
    for info, manifest, metadata, report in zip(infos[1:], manifests[1:], rows[1:], reports, strict=True):
        if report['source_manifest_sha256'] != source_sha:
            raise ValueError('Filtered output does not match the selected original')
        if manifest['source_episode_ids'] != manifests[0]['source_episode_ids']:
            raise ValueError('Episode identities/order differ')
        if sorted(metadata) != ids or len(ids) != report['episodes']:
            raise ValueError('Episode counts differ')
        if [p['episode_index'] for p in report['per_episode']] != ids:
            raise ValueError('Filter report episode order differs')
        if cameras != [k for k, v in info['features'].items() if v['dtype'] == 'video'] or info['fps'] != infos[0]['fps']:
            raise ValueError('Camera sets/FPS differ')
    labels = {'observation.images.image': '외부 카메라', 'observation.images.wrist_image': '손목 카메라',
              'observation.images.image2': '외부 카메라 2'}
    media_names = ['original', *['filtered' if i == 0 else 'filtered_' + str(i + 1) for i in range(len(reports))]]
    episodes = []; paths = []
    for index, ep in enumerate(ids):
        n = int(rows[0][ep]['length'])
        variants = []
        for root, info, metadata, report in zip(roots[1:], infos[1:], rows[1:], reports, strict=True):
            item = report['per_episode'][index]
            removed = set()
            for start, end in item['removed_ranges']:
                if not 0 <= start < end <= n or removed.intersection(range(start, end)):
                    raise ValueError('Invalid/overlapping removal ranges')
                removed.update(range(start, end))
            kept = [frame for frame in range(n) if frame not in removed]
            if not kept or item['input_frames'] != n or len(kept) != item['output_frames'] or int(metadata[ep]['length']) != len(kept):
                raise ValueError('Report/frame counts disagree')
            row = metadata[ep]
            frame_file = root / info['data_path'].format(chunk_index=int(row['data/chunk_index']), file_index=int(row['data/file_index']))
            # A v3 file may contain several episodes: compare only this episode.
            mapping = pq.read_table(frame_file, columns=['episode_index', 'filtering.input_frame_index']).to_pydict()
            actual = [frame for episode, frame in zip(mapping['episode_index'], mapping['filtering.input_frame_index'], strict=True) if int(episode) == ep]
            if actual != kept:
                raise ValueError('Actual filtered frame map differs from report')
            variants.append({**item, 'kept': kept})
        panels = []
        for root, info, metadata, media_name in zip(roots, infos, rows, media_names, strict=True):
            row = metadata[ep]; clips = []
            for camera in cameras:
                path = root / info['video_path'].format(video_key=camera,
                    chunk_index=int(row[f'videos/{camera}/chunk_index']), file_index=int(row[f'videos/{camera}/file_index']))
                if not path.is_file(): raise FileNotFoundError(path)
                paths.append(path)
                clips.append({'camera': camera, 'label': labels.get(camera, camera),
                    'url': quote('media/' + media_name + '/' + str(path.relative_to(root / 'videos')), safe='/'),
                    'start': float(row[f'videos/{camera}/from_timestamp']), 'end': float(row[f'videos/{camera}/to_timestamp'])})
            panels.append(clips)
        episodes.append({'episode_index': ep, 'input_frames': n, 'task': ' / '.join(rows[0][ep]['tasks']), 'variants': variants, 'panels': panels})
    for i, report in enumerate(reports):
        if sum(e['input_frames'] for e in episodes) != report['input_frames'] or sum(e['variants'][i]['output_frames'] for e in episodes) != report['output_frames']:
            raise ValueError('Total counts disagree')
    data = {'source': roots[0].name, 'fps': infos[0]['fps'], 'inputFrames': sum(e['input_frames'] for e in episodes),
            'datasets': [root.name for root in roots], 'variants': [{'name': root.name, 'outputFrames': report['output_frames'], 'settings': report['settings']} for root, report in zip(roots[1:], reports, strict=True)], 'episodes': episodes}
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    output.parent.mkdir(parents=True, exist_ok=True)
    media = output.parent / 'media'; media.mkdir(exist_ok=True)
    for label, root in zip(media_names, roots, strict=True):
        path = media / label
        if path.is_symlink():
            if path.resolve() != root / 'videos': raise FileExistsError('Media link belongs to another dataset')
        elif path.exists(): raise FileExistsError('Existing media path is not a comparison link')
        else: path.symlink_to(os.path.relpath(root / 'videos', media), target_is_directory=True)
    temporary = output.with_suffix('.html.tmp')
    temporary.write_text((HERE / 'filter_comparison.html').read_text().replace('__COMPARISON_DATA__', payload)); temporary.replace(output)
    verification = {'episodes': len(episodes), 'dataset_count': len(roots), 'camera_count': len(cameras),
        'video_references': len(paths), 'all_video_paths_exist': True, 'frame_maps_verified': True,
        'input_frames': data['inputFrames'], 'variants': [{'dataset': root.name, 'output_frames': report['output_frames'], 'removed_frames': report['removed_frames'], 'manifest_sha256': digest(root / 'conversion_manifest.json')} for root, report in zip(roots[1:], reports, strict=True)],
        'videos_reencoded': False, 'source_manifest_sha256': source_sha, 'html_sha256': digest(output)}
    (output.parent / 'comparison_verified.json').write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2)); print('HTML: ' + str(output))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='coffee_making')
    parser.add_argument('--filtered', nargs='+', default=['coffee_making_noops'])
    parser.add_argument('--output', type=Path, default=HERE.parent / 'outputs/coffee_making_noop_comparison/index.html')
    args = parser.parse_args()
    config = yaml.safe_load((HERE.parents[2] / 'global_config.yaml').read_text())
    root = Path(config['dataset_root'])
    if not root.is_absolute(): root = ROOT / root
    for name in (args.source, *args.filtered):
        if Path(name).name != name or name in ('', '.', '..'): parser.error('Dataset selectors must be single folder names')
    build(root / args.source, [root / name for name in args.filtered], args.output)


if __name__ == '__main__':
    main()
