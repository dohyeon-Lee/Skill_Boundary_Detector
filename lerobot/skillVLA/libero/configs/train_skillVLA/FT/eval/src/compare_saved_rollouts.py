#!/usr/bin/env python3
"""Build a synchronized comparison of saved LIBERO FT5K rollouts; no inference."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1] / 'outputs'
RUNS = [
    ('분리형 · 외부 Term1', 'r5_th0.3/term_separate/ft5k_pred20k_sr66'),
    ('nogrip · 외부 Term1', 'r5_th0.3/term_nogrip/ft5k_pred20k_extTerm1_sr56'),
    ('nogrip · 내장 Term', 'r5_th0.3/term_nogrip/ft5k_pred20k_sr61'),
    ('grip · 내장 Term', 'r5_th0.3/term_grip/ft5k_pred20k_sr53'),
]


def build() -> Path:
    out = ROOT / 'r5_th0.3/together_ft5k'
    out.mkdir(parents=True, exist_ok=True)
    def link(path):
        path = Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return quote(os.path.relpath(path, out), safe='/')

    runs = []
    for name, relative in RUNS:
        folder = ROOT / relative
        metric = folder / 'metrics/eval_info_merged.json'
        data = json.loads(metric.read_text())
        if len(data) != 1:
            raise ValueError(f'Expected one model in {metric}')
        label, result = next(iter(data.items()))
        tasks = {}
        for row in result['per_task']:
            m = row['metrics']
            videos = {}
            for path in m['video_paths']:
                match = re.fullmatch(r'eval_episode_(\d+)\.mp4', Path(path).name)
                if match:
                    videos[int(match[1])] = link(path)
            desc = ''
            if m.get('episode_metadata_paths'):
                desc = json.loads(Path(m['episode_metadata_paths'][0]).read_text()).get('task_description', '')
            key = f"{row['task_group']}:{row['task_id']}"
            tasks[key] = dict(id=row['task_id'], group=row['task_group'], description=desc,
                successes=m['successes'], sr=m['pc_success'], videos=videos,
                trace=link(m['skill_html_paths'][0]))
        runs.append(dict(name=name, label=label, sr=result['overall']['pc_success'],
            metrics=link(metric), tasks=tasks))
    keys = sorted(set.intersection(*(set(r['tasks']) for r in runs)),
                  key=lambda k: (runs[0]['tasks'][k]['group'], runs[0]['tasks'][k]['id']))
    pairs = []
    for key in keys:
        tasks = [r['tasks'][key] for r in runs]
        episodes = sorted(set.intersection(*(set(t['videos']) for t in tasks)))
        for ep in episodes:
            pairs.append(dict(key=key, task=tasks[0]['id'], episode=ep,
                description=next((t['description'] for t in tasks if t['description']), key),
                videos=[t['videos'][ep] for t in tasks],
                successes=[bool(t['successes'][ep]) for t in tasks],
                traces=[t['trace'] for t in tasks]))
    if len(keys) != 10 or len(pairs) != 50:
        raise ValueError(f'Unexpected coverage: {len(keys)} tasks, {len(pairs)} saved video sets')
    payload = dict(runs=runs, pairs=pairs, keys=keys)
    serialized = json.dumps(payload, ensure_ascii=False).replace('<', '\\u003c')
    template = Path(__file__).with_name('saved_rollouts_comparison.html').read_text()
    (out / 'index.html').write_text(template.replace('__PAYLOAD__', serialized))
    (out / 'comparison.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f'{out / "index.html"}\n{len(pairs)} synchronized sets / {len(pairs)*len(runs)} videos')
    return out / 'index.html'


if __name__ == '__main__':
    build()
