"""Preview deterministic one-episode/task combinations with separate PCA/labels."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import html
import json
import os
from pathlib import Path
import sys
import uuid

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import episode_combinations
import preview_build
import selected_ft_data as selected
import visualize_sbd as preview

parallel = selected.parallel


def describe(config_path):
    raw = parallel.read_yaml(config_path)
    cfg = preview._merge_global(config_path, {'dataset': raw['dataset']})
    cat = episode_combinations.catalogue(cfg)
    choices = selected.build_choices(raw['dataset'])
    configs = []
    for row in cat['combinations']:
        child = deepcopy(raw)
        child['dataset'].update(prepare_selected=True, combination_id=[],
            episode_selection='per_task', n_episodes=1, episode_ids=row['episode_ids'],
            resolved_combination={'id': row['combination_id'], 'seed': cat['seed'],
                'signature': cat['signature'], 'source_episode_ids': row['source_episode_ids']})
        configs.append(child)
    first = selected.selection_spec({**cfg, 'dataset': configs[0]['dataset']})
    identity = {'catalogue': cat['signature'], 'count': cat['count'], 'first_build': first['identity']}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:10]
    output = parallel.FT / 'outputs' / (
        f"sbd_combinations_{cat['source']}_seed{cat['seed']}_n{cat['count']}_{digest}")
    return raw, cat, choices, configs, output


def prepare(config_path):
    raw, cat, choices, configs, output = describe(config_path)
    bundle = parallel.FT / '.parallel_runs' / ('combinations-' + datetime.now().strftime('%Y%m%d-%H%M%S')
                                              + '-' + uuid.uuid4().hex[:8])
    bundle.mkdir(parents=True)
    parallel.freeze_layers(config_path, bundle)
    children, first = [], None
    for row, config in zip(cat['combinations'], configs, strict=True):
        cid = row['combination_id']
        file = bundle / f'combination_{cid:03d}.yaml'
        file.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
        spec, child = preview_build.prepare(file, target=True, bundle=bundle / f'combination_{cid:03d}')
        spec['render_output'] = str(output / f'combination_{cid:03d}')
        selected.write_json(child / 'preparation.json', spec)
        children.append({'id': cid, 'bundle': str(child), 'html': spec['render_output'] + '/index.html'})
        first = first or spec
    spec = {'catalogue': cat, 'choices': choices, 'children': children, 'output': str(output),
            'target': first['target'], 'args': first['args'], 'build_settings': first['build_settings']}
    selected.write_json(bundle / 'preparation.json', spec)
    return spec, bundle


def resolved_settings(config_path):
    _, cat, _, configs, output = describe(config_path)
    # Use the native per-selection resolver to stage DP/FSQ/PT/calibration inputs.
    folder = parallel.FT / '.parallel_runs' / ('combination-inputs-' + uuid.uuid4().hex[:8])
    folder.mkdir(parents=True)
    parallel.freeze_layers(config_path, folder)
    file = folder / 'first.yaml'
    file.write_text(yaml.safe_dump(configs[0], sort_keys=False))
    settings = preview_build.resolved_settings(file, target=True)
    settings.update(output_dir=str(output), n_episodes=len(cat['task_ids']) * cat['count'])
    return settings


def ready(child):
    spec = json.loads((Path(child['bundle']) / 'preparation.json').read_text())
    try:
        proof = json.loads((Path(spec['build_run']) / 'selected_ft_build.json').read_text())
        if proof.get('identity') != spec['identity']:
            raise ValueError(f"Combination {child['id']} has a mismatched selected-build proof")
        return preview.selection(Path(spec['preview_config']), selected_episodes=True)
    except FileNotFoundError:
        return None


def start(config_path, *, dry_run=False, no_build=False):
    spec, bundle = prepare(config_path)
    missing = [child['id'] for child in spec['children'] if ready(child) is None]
    print(json.dumps({'seed': spec['catalogue']['seed'], 'count': spec['catalogue']['count'],
        'combinations': spec['catalogue']['combinations'], 'missing_builds': missing,
        'output': spec['output'], 'record': str(bundle)}, ensure_ascii=False, indent=2), flush=True)
    if dry_run:
        return 0
    if missing and no_build:
        raise FileNotFoundError(f'Missing combination builds: {missing}; omit --no-build to prepare them')
    if missing:
        print('One GPU job will prepare combinations sequentially; no FT training is submitted.', flush=True)
        return selected.submit_preparation(spec, bundle, {**os.environ, 'FT_PREPARATION_KIND': 'combinations'})
    return run(bundle)


def horizontal_report(child, row):
    path = Path(child['html'])
    content = path.read_text()
    style = '''<style>
body{max-width:none;padding:8px}body>h1,.comparison-note{display:none}
.grid{display:flex;flex-direction:row;gap:14px;overflow-x:auto;scroll-snap-type:x proximity;padding:8px 0 16px}
.grid>.task{display:none}.grid>.card{flex:0 0 min(600px,90vw);min-width:340px;scroll-snap-align:start;overflow:hidden}
.combo-task-title{font-size:15px;color:#d4e8ff;margin:4px}.card .compare-chart img{max-height:330px}
.card .video-focus{width:min(100%,320px)}.card .video-stage{width:100%}
</style>'''
    js = r'''<script>
const comboRow=ROW;
const strip=document.querySelector('.grid');
document.querySelectorAll('.grid>.card').forEach((card,i)=>{
 const heading=document.createElement('h3');heading.className='combo-task-title';
 heading.textContent=`Task ${comboRow.task_ids[i]} · 원본 task 내 ep ${comboRow.episode_ids[i][0]} · 원본 ep ${comboRow.source_episode_ids[i]}`;
 const caption=card.querySelector('.cap');
 if(caption)caption.textContent=caption.textContent.replace(/task 내 episode \d+/,`task 내 episode ${comboRow.episode_ids[i][0]}`);
 const task=card.previousElementSibling;
 if(task&&task.classList.contains('task'))heading.title=task.textContent;
 card.prepend(heading);
});
strip.tabIndex=0;strip.setAttribute('aria-label','조합 내 task별 에피소드, 좌우로 스크롤');
strip.addEventListener('wheel',event=>{
 if(event.ctrlKey||Math.abs(event.deltaX)>Math.abs(event.deltaY))return;
 const before=strip.scrollLeft;strip.scrollLeft+=event.deltaY*(event.deltaMode===1?20:1);
 if(strip.scrollLeft!==before)event.preventDefault();
},{passive:false});
strip.addEventListener('keydown',event=>{if(['ArrowLeft','ArrowRight'].includes(event.key)){
 strip.scrollBy({left:event.key==='ArrowRight'?540:-540,behavior:'smooth'});event.preventDefault();}});
</script>'''.replace('ROW', json.dumps(row, ensure_ascii=False))
    content = content.replace('</head>', style + '</head>', 1).replace('</body>', js + '</body>', 1)
    (path.parent / 'horizontal.html').write_text(content)


def gallery(spec):
    output = Path(spec['output'])
    output.mkdir(parents=True, exist_ok=True)
    cat, choices = spec['catalogue'], spec['choices']
    sections = []
    for row, child in zip(cat['combinations'], spec['children'], strict=True):
        horizontal_report(child, row)
        cid = row['combination_id']
        label = ' · 기준 조합: 각 task의 첫 에피소드' if row.get('is_baseline') else ' · 랜덤 조합'
        sections.append(f"""<section id='combination-{cid}'><h2>조합 {cid}{label}</h2>
<p><code>combination_id: [{cid}]</code> <button data-copy='combination_id: [{cid}]'>설정 복사</button>
<a href='combination_{cid:03d}/index.html'>세로로 보기</a></p>
<details><summary>원본 에피소드 선택 번호</summary><pre>{html.escape('episode_ids: ' + json.dumps(row['episode_ids']))}</pre></details>
<iframe loading='lazy' title='조합 {cid}의 task별 에피소드' src='combination_{cid:03d}/horizontal.html'></iframe></section>""")
    links = ' '.join(f"<a href='#combination-{r['combination_id']}'>조합 {r['combination_id']}</a>" for r in cat['combinations'])
    title = f"LIBERO task당 1ep · 조합 {cat['count']}개"
    page = f"""<!doctype html><html lang='ko'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>{title}</title><style>
body{{background:#10151e;color:#e6edf5;font-family:sans-serif;text-align:center;margin:auto;max-width:1900px;padding:16px}}
section{{background:#192231;border-radius:12px;margin:24px 0;padding:12px}}iframe{{width:100%;height:880px;border:0}}
a{{color:#8fc9ff;margin:6px}}pre{{white-space:pre-wrap}}button{{cursor:pointer;padding:6px 12px}}nav{{position:sticky;top:0;background:#10151e;padding:12px;z-index:2}}
</style><h1>{title}</h1><p>source: {html.escape(cat['source'])} · seed {cat['seed']} · PCA {choices['pca_source'].upper()} · mean {choices['mean_source'].upper()}</p>
<p>1번은 각 task의 첫 번째 에피소드로 고정한 기준 조합입니다. 나머지는 seed로 선택한 랜덤 조합입니다.</p>
<p>각 조합의 영상 위에서 휠을 움직이면 task들을 가로로 볼 수 있어요. 같은 조합으로 학습하려면 common YAML의 combination_id에 번호를 넣으세요.</p>
<nav>{links}</nav>{''.join(sections)}<p><a href='combinations.json'>조합·빌드 기록</a></p>
<script>document.querySelectorAll('[data-copy]').forEach(button=>button.onclick=async()=>{{
try{{await navigator.clipboard.writeText(button.dataset.copy);button.textContent='복사됨';}}
catch{{window.prompt('설정을 복사하세요',button.dataset.copy);}}}});</script></html>"""
    (output / 'index.html').write_text(page)
    selected.write_json(output / 'combinations.json', spec)
    print(f"HTML: {output / 'index.html'}", flush=True)


def run(bundle):
    spec = json.loads((bundle / 'preparation.json').read_text())
    status = bundle / 'preparation_status.json'
    done = 0
    try:
        for child in spec['children']:
            selected.write_json(status, {'state': 'PREPARING_COMBINATIONS', 'completed': done,
                'total': len(spec['children']), 'current': child['id'], 'training_submitted': False})
            cached = ready(child)
            visibility = os.environ.get('CUDA_VISIBLE_DEVICES')
            try:
                if cached is None:
                    preview_build.run(Path(child['bundle']))
                else:
                    plan, reference, builds, groups = cached
                    plan['output'] = str(Path(child['html']).parent)
                    os.environ['CUDA_VISIBLE_DEVICES'] = ''
                    preview.render(plan, reference, builds, groups)
            finally:
                if visibility is None:
                    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
                else:
                    os.environ['CUDA_VISIBLE_DEVICES'] = visibility
            done += 1
        gallery(spec)
        selected.write_json(status, {'state': 'COMPLETED', 'completed': done, 'total': done,
            'training_submitted': False, 'html': spec['output'] + '/index.html'})
        return 0
    except Exception as error:
        selected.write_json(status, {'state': 'FAILED', 'reason': str(error), 'completed': done,
            'total': len(spec['children']), 'training_submitted': False})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    raise SystemExit(run(parser.parse_args().bundle.resolve()))
