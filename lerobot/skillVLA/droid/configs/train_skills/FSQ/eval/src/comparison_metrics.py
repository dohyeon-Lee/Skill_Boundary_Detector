"""CPU-only, shared-motion diagnostics for sealed DROID FSQ evaluations.

Can also backfill existing reports: python comparison_metrics.py --plan plan.json.
No checkpoint loading, encoding, dataset mutation or video rendering is performed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import os
from pathlib import Path
import re
import runpy

import numpy as np

META = ('episode_id', 'task_id', 'skill_index', 'frame_start', 'frame_end', 'length')
VERSION = 'droid_fsq_motion_comparison_v1'


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name('.' + path.name + '.tmp')
    temp.write_text(text, encoding='utf-8')
    temp.replace(path)


def json_write(path, value):
    write(path, json.dumps(value, indent=2, allow_nan=False))


def usage(tokens, levels):
    size = int(np.prod(levels))
    if tokens.size == 0 or np.any((tokens < 0) | (tokens >= size)):
        raise ValueError('Empty or out-of-range FSQ tokens')
    counts = np.bincount(tokens, minlength=size)
    p = counts / len(tokens)
    axes, stride = [], 1
    for level in levels:
        c = np.bincount((tokens // stride) % level, minlength=level)
        axes.append(dict(counts=c.tolist(), dominant_fraction=float(c.max() / len(tokens))))
        stride *= level
    return dict(used=int((counts > 0).sum()), size=size, counts=counts.tolist(),
        effective=float(np.exp(-np.sum(p[p > 0] * np.log(p[p > 0])))),
        top1_fraction=float(p.max()), top5_fraction=float(np.sort(p)[-5:].sum()), axes=axes)


def standardize(values):
    # Balance metres and radians, without images, gripper, duration or model latents.
    center = values.mean(axis=(0, 1), keepdims=True)
    scale = values.std(axis=(0, 1), keepdims=True)
    return ((values - center) / np.maximum(scale, 1e-8)).reshape(len(values), -1)


def neighbor_graph(x, episodes, seed=42, max_queries=4000, k=10):
    from scipy.spatial.distance import cdist
    rng = np.random.default_rng(seed)
    queries = np.sort(rng.choice(len(x), min(len(x), max_queries), replace=False))
    if len(np.unique(episodes)) < 2:
        return []
    graph = []
    for start in range(0, len(queries), 128):
        batch = queries[start:start + 128]
        distances = cdist(x[batch], x, metric='sqeuclidean')
        for q, d in zip(batch, distances, strict=True):
            allowed = episodes != episodes[q]
            d[~allowed] = np.inf
            count = min(k, int(allowed.sum()))
            ix = np.argpartition(d, count - 1)[:count]
            graph.append((int(q), ix))
    return graph


def cohesion(x, tokens, episodes, graph, size):
    centers = np.zeros((size, x.shape[1]))
    for token in np.unique(tokens):
        centers[token] = x[tokens == token].mean(axis=0)
    total = float(np.square(x - x.mean(axis=0)).sum())
    residual = np.square(x - centers[tokens]).sum(axis=1)
    variance = None if total < 1e-12 else 1 - float(residual.sum()) / total
    observed, chance = [], []
    # Match the chance baseline to each query's eligible, different-episode pool.
    counts = np.bincount(tokens, minlength=size)
    by_ep = {ep: np.bincount(tokens[episodes == ep], minlength=size) for ep in np.unique(episodes)}
    for q, neighbors in graph:
        observed.append(float(np.mean(tokens[neighbors] == tokens[q])))
        eligible = counts - by_ep[episodes[q]]
        chance.append(float(eligible[tokens[q]] / eligible.sum()))
    obs, base = (float(np.mean(v)) if v else None for v in (observed, chance))
    adjusted = None if base is None or base >= 1 - 1e-12 else (obs - base) / (1 - base)
    return dict(variance_explained=variance, neighbor_agreement=obs, neighbor_chance=base,
        adjusted_neighbor_agreement=adjusted, query_count=len(graph)), centers, residual


def extract_features(dataset, meta):
    import pyarrow.parquet as pq
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation
    info = json.loads((dataset / 'meta/info.json').read_text())
    fps = float(info['fps'])
    by_ep = {}
    for i, ep in enumerate(meta['episode_id']):
        by_ep.setdefault(int(ep), []).append(i)
    paths, speeds = [None] * len(meta['episode_id']), [None] * len(meta['episode_id'])
    facts, seen = [None] * len(paths), set()
    columns = ['episode_index', 'frame_index', 'observation.states.ee_state', 'action']
    for file in sorted((dataset / 'data').rglob('*.parquet')):
        table = pq.read_table(file, columns=columns).to_pandas()
        for ep, rows in table.groupby('episode_index', sort=False):
            ep = int(ep)
            if ep not in by_ep:
                continue
            # Converted DROID stores one complete episode in each parquet.
            if ep in seen:
                raise ValueError('Motion diagnostics require complete episodes per parquet')
            seen.add(ep)
            rows = rows.sort_values('frame_index')
            if not np.array_equal(rows.frame_index, np.arange(len(rows))):
                raise ValueError(f'Noncontiguous episode frames: {ep}')
            state, action = np.stack(rows['observation.states.ee_state']), np.stack(rows.action)
            if state.shape != (len(rows), 6) or not np.isfinite(state).all():
                raise ValueError(f'Invalid measured EEF XYZ/rotvec: {ep}')
            for i in by_ep[ep]:
                start, end = int(meta['frame_start'][i]), int(meta['frame_end'][i])
                s = state[start:end].astype(float)
                if start < 0 or end > len(state) or len(s) != int(meta['length'][i]) or not len(s):
                    raise ValueError(f'Invalid skill interval: {ep}/{start}:{end}')
                rot = Rotation.from_rotvec(s[:, 3:])
                delta = np.c_[np.diff(s[:, :3], axis=0), (rot[1:] * rot[:-1].inv()).as_rotvec()]
                position = np.c_[s[:, :3] - s[0, :3], (rot * rot[0].inv()).as_rotvec()]
                velocity = gaussian_filter1d(delta * fps, 2., axis=0, mode='nearest') if len(delta) else np.zeros((1, 6))
                def sample(v):
                    return np.stack([np.interp(np.linspace(0, len(v) - 1, 16), np.arange(len(v)), v[:, j]) for j in range(6)], axis=1)
                paths[i], speeds[i] = sample(position), sample(velocity)
                facts[i] = [len(s) / fps, np.linalg.norm(delta[:, :3], axis=1).sum() * 100,
                    np.rad2deg(np.linalg.norm(delta[:, 3:], axis=1).sum()),
                    *(position[-1, :3] * 100), float(np.median(action[start:end, -1]))]
    if any(p is None for p in paths):
        raise ValueError('Missing source motion for encoded skills')
    return dict(path=np.stack(paths), speed=np.stack(speeds), facts=np.asarray(facts))


def jitter_metrics(output, clean):
    path = output / 'artifacts/skill_boundary_jitter_sweep.npz'
    if not path.is_file():
        return []
    results = []
    with np.load(path, allow_pickle=False) as sweep:
        for j, offset in enumerate(sweep['offsets']):
            if int(offset) not in (1, 4, 8, 10):
                continue
            valid = sweep['valid'][:, j]
            n = int(valid.sum())
            results.append(dict(offset_frames=int(offset), valid_pairs=n,
                same_code_fraction=float(((sweep['tokens'][:, j] == clean[None]) & valid).sum() / n) if n else None))
    return results


def render(report, directory):
    template = Path(__file__).with_name('comparison_report.html').read_text()
    # Embed the data: file/VSCode/HTTP previews need no fetch or external libraries.
    payload = {**report, 'models': [{**m, 'gallery_href': os.path.relpath(
        Path(m['output']) / 'index.html', directory)} for m in report['models']]}
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    return template.replace('__FSQ_REPORT_JSON__', data).replace(
        '__REPRESENTATIVE_VIDEOS_JS__', Path(__file__).with_name('representative_videos.js').read_text()).replace(
        '__LATENT_DISTRIBUTION_JS__', Path(__file__).with_name('latent_distribution.js').read_text())


def representative_indices(ids, residual, available):
    """Disjoint near/median/far examples in the same measured 6D path space.

    Rank all code members, but only select clips present in the sealed gallery.
    Exact distance order takes precedence over episode diversity. Small codes
    are split across the groups without duplicating a skill to fill nine slots.
    """
    ordered = ids[np.argsort(residual[ids], kind='stable')]
    rank = {int(i): j for j, i in enumerate(ordered)}
    candidates = [int(i) for i in ordered if int(i) in available]
    n = min(9, len(candidates))
    near_n = (n + 2) // 3
    far_n = (n - near_n + 1) // 2
    near = candidates[:near_n]
    far = list(reversed(candidates[len(candidates) - far_n:])) if far_n else []
    selected = set(near + far)
    median_distance = float(np.median(np.sqrt(residual[ids]))) if len(ids) else 0.
    middle = sorted((i for i in candidates if i not in selected),
        key=lambda i: (abs(float(np.sqrt(residual[i])) - median_distance), rank[i]))[:n - len(selected)]
    return [(i, group, rank[i] / max(1, len(ids) - 1))
            for group, indices in [('near', near), ('middle', middle), ('far', far)]
            for i in indices]


def build_report(plan):
    """Read-only analysis of sealed encodings; no dependency on live training YAML."""
    directory = Path(plan['output']) / 'analysis'
    directory.mkdir(parents=True, exist_ok=True)
    features, reference, models = {}, None, []
    same_ordered = True
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        for row in plan['models']:
            output, dataset = Path(row['output']), Path(row['dataset_dir'])
            if not (output / 'evaluation_complete.json').is_file():
                raise ValueError(f'Only completed evaluations can be analyzed: {output}')
            with np.load(output / 'artifacts/skill_latents.npz', allow_pickle=False) as z:
                meta, tokens = {k: z[k].copy() for k in META}, z['tokens'].astype(int)
            identity = hashlib.sha256(str(dataset.resolve()).encode() + b''.join(meta[k].tobytes() for k in META)).hexdigest()
            same_ordered &= reference is None or identity == reference
            reference = identity if reference is None else reference
            if identity not in features:
                print(f'FSQ diagnostics: measured EEF features for {len(tokens)} skills', flush=True)
                raw = extract_features(dataset, meta)
                x = {key: standardize(raw[key]) for key in ('path', 'speed')}
                graphs = {key: neighbor_graph(v, meta['episode_id']) for key, v in x.items()}
                features[identity] = raw, x, graphs
            raw, x, graphs = features[identity]
            continuous = runpy.run_path(str(Path(__file__).with_name('continuous_latents.py')))['ensure'](row)
            if len(continuous) != len(tokens):
                raise ValueError('Continuous/quantized skill counts differ')
            u = usage(tokens, row['levels'])
            motion, centers, residual = {}, None, None
            for key in ('path', 'speed'):
                result, c, r = cohesion(x[key], tokens, meta['episode_id'], graphs[key], u['size'])
                motion[key] = result
                if key == 'path':
                    centers, residual = c, r
            manifest = json.loads((output / 'metrics/manifest.json').read_text())
            records = {(int(r['episode_id']), int(r['skill_index']), int(r['frame_start']), int(r['frame_end'])): r
                       for r in manifest['records'].values()}
            codes = []
            for token, count in enumerate(u['counts']):
                ids = np.flatnonzero(tokens == token)
                f = raw['facts'][ids]
                available = {}
                for i in ids:
                    ep = int(meta['episode_id'][i])
                    key = (ep, int(meta['skill_index'][i]), int(meta['frame_start'][i]), int(meta['frame_end'][i]))
                    r = records.get(key)
                    if r is not None:
                        available[int(i)] = (key, r)
                def examples(squared_distances):
                    reps, rep_ids = [], []
                    for i, group, percentile in representative_indices(ids, squared_distances, available):
                        key, r = available[i]
                        video = output / r['video_path']
                        if not video.is_file():
                            raise FileNotFoundError(video)
                        fps, offset = float(r['video_fps']), float(r.get('video_from_timestamp', 0))
                        href = os.path.relpath(video, directory) + f'#t={offset + key[2]/fps:.3f},{offset + key[3]/fps:.3f}'
                        reps.append(dict(episode_id=key[0], skill_index=key[1], href=href,
                            group=group, group_number=1 + sum(rep['group'] == group for rep in reps),
                            centroid_distance=float(np.sqrt(squared_distances[i])),
                            distance_percentile=percentile))
                        rep_ids.append(i)
                    return reps, [(raw['path'][i, :, :3] * 100).tolist() for i in rep_ids]

                reps, paths = examples(residual)
                latent_center = continuous[ids].mean(axis=0) if count else np.zeros(continuous.shape[1])
                latent_distances = np.square(continuous - latent_center).sum(axis=1)
                latent_reps, latent_paths = examples(latent_distances)
                codes.append(dict(token=token, count=count, fraction=count / len(tokens),
                    episode_count=int(len(np.unique(meta['episode_id'][ids]))),
                    median_duration_s=float(np.median(f[:, 0])) if count else None,
                    median_path_cm=float(np.median(f[:, 1])) if count else None,
                    median_rotation_deg=float(np.median(f[:, 2])) if count else None,
                    mean_net_xyz_cm=f[:, 3:6].mean(axis=0).tolist() if count else None,
                    median_gripper_command=float(np.median(f[:, 6])) if count else None,
                    path_scatter=float(residual[ids].mean() / x['path'].shape[1]) if count else None,
                    mean_xyz_path_cm=(raw['path'][ids, :, :3].mean(axis=0) * 100).tolist() if count else [],
                    representative_xyz_paths_cm=paths,
                    gallery_skill_count=len(available),
                    representatives=reps,
                    continuous_selection=dict(representatives=latent_reps,
                        representative_xyz_paths_cm=latent_paths,
                        centroid=latent_center.tolist(), coordinates=continuous[ids].tolist(),
                        selected_coordinates=[continuous[next(i for i in ids
                            if int(meta['episode_id'][i]) == rep['episode_id']
                            and int(meta['skill_index'][i]) == rep['skill_index'])].tolist() for rep in latent_reps],
                        mean_squared_distance=float(latent_distances[ids].mean()) if count else None)))
            models.append(dict(label=f'{row["action_space"]} / epoch{row["checkpoint"]}',
                display_name=row.get('display_name'), gallery_available=row.get('gallery_available', True),
                coordinate_frame=row.get('coordinate_frame', '로봇 base 좌표'),
                run_name=row['run_name'], checkpoint=row['checkpoint'], output=str(output),
                dataset=str(dataset), ordered_skills_sha256=identity,
                checkpoint_sha256=json.loads((output / 'evaluation_contract.json').read_text())['checkpoint_sha256'],
                encoded_artifact_sha256=hashlib.sha256((output / 'artifacts/skill_latents.npz').read_bytes()).hexdigest(),
                skills=len(tokens), usage=u, motion=motion, codes=codes, boundary_jitter=jitter_metrics(output, tokens)))
    report = dict(format=VERSION, same_ordered_skills=bool(same_ordered), models=models,
        representative_selection=dict(groups=['near', 'middle', 'far'], per_group=3,
            no_duplicate_skills_within_panel=True,
            continuous_distance='Euclidean distance of bounded coordinates immediately before rounding from their within-code empirical mean; all dimensions, no whitening'),
        method='All encoded source skills, not just video-gallery samples. Measured recorded-frame EEF XYZ and SO(3) rotation, relative to each skill start, resampled to 16 points; separate velocity profiles at dataset FPS with sigma=2-frame Gaussian smoothing. Pooled per-axis standardization. Up to 4,000 deterministic queries (seed 42), 10 nearest skills from different episodes; exact per-query different-episode chance baseline. Translation and rotation are balanced; gripper/duration/images are excluded from cohesion distances. Profiles retain commanded gripper statistics. Video examples: up to three nearest the code centroid, three nearest its median radial distance, and three farthest, among gallery clips; disjoint skills, distance priority over episode diversity. Distance percentiles are ranks among all code members. Small codes use fewer clips without duplication. A second independent selection uses Euclidean distance in bounded FSQ coordinates immediately before rounding, relative to the within-code continuous centroid, without whitening. All latent dimensions contribute; the scatter shows axes 1/2 and 1/3. The two selection panels display the measured EEF trajectories of their own selected clips. If source selections differ, metrics use separate feature populations and are not a matched comparison.')
    json_write(directory / 'report.json', report)
    for name, rows in [('summary', [dict(model=m['label'], skills=m['skills'], used=m['usage']['used'],
            total=m['usage']['size'], effective=m['usage']['effective'], top5_fraction=m['usage']['top5_fraction'],
            path_cohesion=m['motion']['path']['adjusted_neighbor_agreement'], speed_cohesion=m['motion']['speed']['adjusted_neighbor_agreement'],
            path_variance_explained=m['motion']['path']['variance_explained']) for m in models]),
            ('code_profiles', [dict(model=m['label'], **{k: v for k, v in c.items() if k not in ('representatives', 'continuous_selection')}) for m in models for c in m['codes']])]:
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
        write(directory / f'{name}.csv', stream.getvalue())
    write(directory / 'index.html', render(report, directory))
    # Add a durable entry point to existing standard video reports, idempotently.
    for target in [Path(plan['output']) / 'compare/index.html', *[Path(r['collection']) / 'index.html' for r in plan['models']]]:
        if target.is_file():
            content = re.sub(r'<!-- FSQ_ANALYSIS_START -->.*?<!-- FSQ_ANALYSIS_END -->', '', target.read_text(), flags=re.S)
            href = html.escape(os.path.relpath(directory / 'index.html', target.parent))
            nav = f'<!-- FSQ_ANALYSIS_START --><p><a href="{href}">Code usage · motion cohesion · code profiles</a></p><!-- FSQ_ANALYSIS_END -->'
            write(target, content.replace('</body>', nav + '</body>') if '</body>' in content else content + nav)
    json_write(directory / 'analysis_complete.json', dict(format=VERSION, models=len(models),
        same_ordered_skills=bool(same_ordered), report='report.json', html='index.html'))
    print('FSQ diagnostics -> ' + str(directory / 'index.html'), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True, help='Resolved evaluation plan JSON')
    build_report(json.loads(parser.parse_args().plan.read_text()))
