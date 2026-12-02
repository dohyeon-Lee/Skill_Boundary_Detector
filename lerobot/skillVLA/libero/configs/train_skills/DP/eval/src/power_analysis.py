"""Offline paired-power dashboard from completed SBD statistics, without inference."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean, pvariance


def _finite(value):
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def build_analysis(inputs: Path, *, task_names=None):
    stats = json.loads((inputs / "consistency_metrics.json").read_text())
    summary = json.loads((inputs / "summary.json").read_text())
    settings = json.loads((inputs / "evaluation_settings.json").read_text())
    selected = settings["source_manifest"]["evaluation_episodes"]
    ids = [int(row["episode_index"]) for row in selected]
    if len(ids) != len(set(ids)):
        raise ValueError("Selected episodes contain duplicates")
    groups = {}
    for row in selected:
        task = int(row["selection_task_id"])
        groups.setdefault(task, []).append(row)
    names = ["power2", "power1"]
    tasks = []
    for task, episodes in sorted(groups.items()):
        metrics = stats["tasks"][str(task)]["experiments"]
        detail, distributions = [], {}
        for row in episodes:
            episode = int(row["episode_index"])
            predictions = summary[str(episode)]
            cuts = {name: predictions[name]["boundaries"] for name in names}
            length = int(row["length"])
            for boundaries in cuts.values():
                if boundaries != sorted(set(boundaries)) or any(not 0 < cut < length for cut in boundaries):
                    raise ValueError(f"Invalid boundaries for episode {episode}")
            detail.append(dict(id=episode, frames=length, cuts=cuts))
        for name in names:
            counts = [len(episode["cuts"][name]) + 1 for episode in detail]
            m = metrics[name]
            if (len(counts) != m["episodes"] or sum(counts) != m["total_skills"]
                    or not math.isclose(mean(counts), m["mean_skill_count"])
                    or not math.isclose(pvariance(counts), m["skill_count_variance"], abs_tol=1e-12)):
                raise ValueError(f"Summary/statistics mismatch for task {task}, {name}")
            distributions[name] = dict(sorted(Counter(counts).items()))
        tasks.append(dict(id=task, name=(task_names or {}).get(task, f"Task {task}"),
                          metrics=metrics, episodes=detail, distributions=distributions))
    if set(groups) != {int(t) for t in stats["tasks"] if t != "overall"}:
        raise ValueError("Statistics and episode selection have different task sets")
    common = [t for t in tasks if all(math.isfinite(t["metrics"][n]["nonempty_aligned_boundary_f1"]) for n in names)]
    overall = {}
    for name in names:
        rows = [t["metrics"][name] for t in tasks]
        nonempty_pairs = sum(r["count_conditioned_nonempty_alignment_pairs"] for r in rows)
        all_pairs = sum(len(t["episodes"]) * (len(t["episodes"]) - 1) // 2 for t in tasks)
        overall[name] = dict(
            total_skills=sum(r["total_skills"] for r in rows),
            mean_skills=sum(r["total_skills"] for r in rows) / len(ids),
            mean_task_variance=mean(r["skill_count_variance"] for r in rows),
            mean_mode_fraction=mean(r["modal_skill_count_fraction"] for r in rows),
            no_split_fraction=sum(r["no_split_fraction"] * r["episodes"] for r in rows) / len(ids),
            common_task_f1=mean(t["metrics"][name]["nonempty_aligned_boundary_f1"] for t in common) if common else None,
            common_f1_tasks=len(common),
            nonempty_pair_coverage=nonempty_pairs / all_pairs if all_pairs else None,
            nonempty_pairs=nonempty_pairs,
            wholly_unsplit_tasks=sum(r["no_split_fraction"] == 1 for r in rows))
    return _finite(dict(tasks=tasks, overall=overall, n_episodes=len(ids),
                        tolerance=stats["definition"]["tolerance_frames"],
                        conditions=dict(dataset=settings["source_manifest"]["dataset_name"],
                                        checkpoint=settings["source_manifest"]["policy_path"].split("/checkpoints/")[-1].split("/")[0])))


def write_analysis(inputs: Path, destination: Path, *, task_names=None, video_prefix="src/players/"):
    if task_names is None:
        for root in Path(__file__).resolve().parents:
            path = root / "tools/lerobot-libero/libero/libero/benchmark/libero_suite_task_map.py"
            if path.is_file():
                task_names = load_task_names(path)
                break
    data = build_analysis(inputs, task_names=task_names)
    data["video_prefix"] = video_prefix
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(PAGE.replace("__DATA__", encoded), encoding="utf-8")
    return data


PAGE = r'''<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LIBERO SBD · Power 2 vs Power 1 분석</title>
<style>
:root{--p2:#2563eb;--p1:#dd7315;--ink:#19283b;--muted:#617187;--line:#dbe3ed}
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:var(--ink);font:15px/1.65 system-ui,sans-serif;text-align:center}
main{max-width:1460px;padding:32px 22px 65px;margin:auto}h1{font-size:30px;margin:4px 0}h2{font-size:22px;margin:0 0 10px}h3{margin:10px 0}
p{margin:10px auto;max-width:1060px}section{background:white;border:1px solid var(--line);border-radius:16px;padding:24px;margin:22px 0;box-shadow:0 5px 25px #24375305}
.muted,small{color:var(--muted)}.legend{display:inline-flex;gap:24px;align-items:center;margin:12px}.p2{color:var(--p2);font-weight:700}.p1{color:var(--p1);font-weight:700}
.badge{padding:4px 12px;border-radius:18px;background:#e8eef8;font-size:13px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:10px;border-bottom:1px solid var(--line);white-space:nowrap;text-align:center}th{background:#edf2f8}td.name{white-space:normal;min-width:230px;font-size:12px;text-align:left}tbody tr:hover{background:#f5f8ff}button,select,input{font:inherit;padding:7px 11px;border:1px solid #c6d2e2;border-radius:7px;background:white;color:var(--ink)}button,a{cursor:pointer}a{color:#235bbb}button:hover{background:#edf3ff}.controls{display:flex;flex-wrap:wrap;justify-content:center;gap:14px;margin:15px 0;align-items:center}.grid{display:grid;grid-template-columns:1.15fr 1fr;gap:20px}.note{background:#eef4ff;border-radius:10px;padding:14px}.warn{background:#fff6e9;border-radius:10px;padding:14px}.chart{width:100%;min-width:850px;height:auto}.scatter{max-width:460px;width:100%}svg text{font:12px system-ui;fill:#516277}.barrow:hover{opacity:.75;cursor:pointer}.detailname{overflow-wrap:anywhere}.strip{position:relative;height:14px;border-radius:4px;margin:5px 0;background:#e9f0fb;min-width:220px}.strip.p1bg{background:#fff0df}.cut{position:absolute;top:0;bottom:0;width:2px;background:var(--p2)}.p1bg .cut{background:var(--p1)}.ep{font-size:12px}.selected{background:#edf3ff}.kpi td:first-child{font-weight:600}.summary{font-size:17px}.metrichelp{min-height:42px}#taskchart{max-height:760px;overflow:auto}#summarytable td{padding:12px 20px}.axis{stroke:#cbd5e1;stroke-width:1}footer{color:var(--muted)}
@media(max-width:850px){.grid{grid-template-columns:1fr}main{padding:20px 10px}section{padding:16px}h1{font-size:24px}}
</style></head><body><main>
<div class="badge">동일한 에피소드 · 동일한 DP / PCA / GMM · power만 변경</div>
<h1>스킬 개수와 분할 일관성</h1><p id="scope" class="muted"></p>
<div class="legend"><span class="p2">● Power 2 · 기존 표준</span><span class="p1">● Power 1</span></div>
<section><h2>전체 비교</h2><div class="scroll"><table id="summarytable" class="kpi"><thead><tr><th>지표</th><th class="p2">Power 2</th><th class="p1">Power 1</th><th>해석</th></tr></thead><tbody></tbody></table></div>
<p id="finding" class="summary"></p><p class="warn">분산이 낮아도 모든 에피소드를 1개 스킬로 두면 일관적으로 보입니다. 미분할 비율·경계 위치 F1을 함께 보세요. 이 분석은 반복 일관성을 측정하며, 의미적으로 올바른 스킬인지 또는 downstream 성능이 좋은지는 별도로 확인해야 합니다.</p></section>
<section><h2>Task별 비교</h2><p>같은 task 안의 20개 에피소드 사이에서 개수가 얼마나 일정한지 비교합니다. 막대 또는 표의 task를 누르면 아래 상세 분석이 바뀝니다.</p>
<div class="controls"><label>지표 <select id="metric"><option value="skill_count_variance">스킬 개수 분산 ↓</option><option value="skill_count_std">스킬 개수 표준편차 ↓</option><option value="mean_skill_count">평균 스킬 개수</option><option value="modal_skill_count_fraction">최빈 개수 일치율 ↑</option><option value="nonempty_aligned_boundary_f1">경계 위치 F1 ↑</option><option value="no_split_fraction">미분할 비율</option></select></label>
<label>정렬 <select id="sort"><option value="id">Task ID</option><option value="delta">Power 1 − Power 2, 큰 순</option><option value="abs">두 power 차이가 큰 순</option><option value="p2">Power 2 값, 큰 순</option></select></label><input id="search" placeholder="Task ID 또는 이름 검색" aria-label="Task 검색"></div>
<p id="metrichelp" class="muted metrichelp"></p><div id="taskchart"></div>
<div class="grid"><div><h3>Task 내 스킬 개수 분산</h3><p class="muted">점 하나 = task 하나. 대각선 위는 power2의 분산이 더 작고, 아래는 power1이 더 작습니다.</p><div id="scatter"></div><p id="wins"></p></div>
<div><h3>해석 기준</h3><p class="note">스킬 수 = 내부 경계 개수 + 1<br>분산 = task별 20개 스킬 개수의 모집단 분산(ddof=0)<br>최빈 개수 일치율 = 가장 흔한 스킬 개수와 같은 에피소드 비율<br>미분할 = 내부 경계가 없는 에피소드(스킬 1개)</p><p>경계 위치는 EEF·action 궤적을 DTW로 맞춘 뒤, 스킬 개수가 같은 에피소드 쌍에서 허용 오차 내 경계가 일치하는지 F1로 계산합니다.</p><p class="warn">경계가 없는 쌍은 위치 F1에서 제외했습니다. 스킬 개수가 다른 쌍도 제외되므로, F1과 함께 비교 가능한 쌍의 비율을 확인하세요. 전체 F1은 두 power 모두 유효한 공통 task만 평균합니다.</p></div></div></section>
<section id="detail"><h2>Task 상세 · <span id="tasktitle"></span></h2><p id="taskname" class="muted detailname"></p><div class="controls"><label>Task <select id="taskselect"></select></label><a id="videolink" target="_blank">영상·점수 나란히 보기 ↗</a></div>
<div class="grid"><div><h3>스킬 개수 분포</h3><div id="histogram"></div></div><div><h3>이 task의 일관성</h3><div id="detailstats" class="scroll"></div></div></div>
<h3>20개 에피소드의 분할 위치</h3><p class="muted">같은 행은 동일한 녹화입니다. 경계는 각 에피소드의 진행률(0–100%)에 표시합니다. 이 그림에는 DTW를 적용하지 않았고, 위 F1에만 DTW를 적용했습니다.</p><div class="scroll"><table><thead><tr><th>원본 episode</th><th>프레임</th><th class="p2">Power 2</th><th class="p1">Power 1</th></tr></thead><tbody id="strips"></tbody></table></div></section>
<section><h2>전체 Task 수치</h2><p class="muted">각 칸은 <span class="p2">power2</span> / <span class="p1">power1</span> 순서입니다. 위의 검색·정렬이 표에도 적용됩니다.</p><button id="download">전체 통계 CSV 다운로드</button><div class="scroll"><table><thead><tr><th>Task</th><th>이름</th><th>스킬 총합</th><th>평균 개수</th><th>표준편차</th><th>분산</th><th>최빈 일치율</th><th>미분할</th><th>위치 F1</th><th>비교 쌍</th></tr></thead><tbody id="tasktable"></tbody></table></div></section>
<footer>사전 계산된 전체 통계와 에피소드별 경계를 사용했습니다. 이 HTML은 외부 라이브러리·네트워크 없이 열립니다. 영상 링크는 별도 원본 리포트가 필요합니다.</footer>
</main><script type="application/json" id="data">__DATA__</script><script>
const D=JSON.parse(document.getElementById('data').textContent),names=['power2','power1'],colors=['#2563eb','#dd7315'];
const $=id=>document.getElementById(id),esc=v=>String(v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const valid=v=>typeof v==='number'&&Number.isFinite(v),fmt=(v,d=3)=>valid(v)?v.toFixed(d):'—',pct=v=>valid(v)?(v*100).toFixed(1)+'%':'—',pair=(m,k,f=fmt)=>names.map((n,i)=>`<span class="p${i===0?2:1}">${f(m[n][k])}</span>`).join(' / ');
const O=D.overall,p2=O.power2,p1=O.power1,common=p2.common_f1_tasks;
$('scope').textContent=`${D.tasks.length}개 task × task당 ${D.tasks[0].episodes.length}개 = ${D.n_episodes.toLocaleString()}개 에피소드 · ${D.conditions.dataset} · DP checkpoint ${D.conditions.checkpoint} · DTW F1 허용 오차 ±${D.tolerance}프레임`;
const summary=[['스킬 총합','total_skills',v=>v.toLocaleString(),'전체 에피소드의 분할 조각 수'],['에피소드당 평균 스킬 수','mean_skills',fmt,'많고 적음 자체가 정답은 아님'],['Task 내 개수 분산의 평균','mean_task_variance',fmt,'낮을수록 task 내 개수가 일정'],['최빈 스킬 개수 일치율','mean_mode_fraction',pct,'높을수록 같은 개수로 분할'],['미분할 에피소드 비율','no_split_fraction',pct,'내부 경계 없음 = 스킬 1개'],['경계 위치 F1 · 공통 task 평균','common_task_f1',fmt,`${common}개 공통 task · 빈 경계 쌍 제외`],['위치 F1 비교 가능 쌍 비율','nonempty_pair_coverage',pct,'동일 개수·비어 있지 않은 쌍 / 모든 task 내 쌍']];
$('summarytable').querySelector('tbody').innerHTML=summary.map(([label,k,f,help])=>`<tr><td>${label}</td><td class="p2">${f(p2[k])}</td><td class="p1">${f(p1[k])}</td><td class="muted">${help}</td></tr>`).join('');
$('finding').textContent=`Power 1은 Power 2보다 총 ${p1.total_skills-p2.total_skills}개(${((p1.total_skills/p2.total_skills-1)*100).toFixed(1)}%) 더 분할했습니다. 이 데이터에서는 Power 2의 개수 분산이 더 작고 최빈 개수 일치율이 더 높지만, 미분할 비율도 더 높습니다.`;
const helps={skill_count_variance:'낮을수록 같은 task에서 스킬 개수가 일정합니다. 서로 다른 task 사이의 분산을 섞지 않았습니다.',skill_count_std:'스킬 개수 분산의 제곱근입니다. 낮을수록 일정합니다.',mean_skill_count:'20개 에피소드의 평균 스킬 개수입니다. 내부 경계 수에 1을 더했습니다.',modal_skill_count_fraction:'가장 흔한 스킬 개수로 분할된 에피소드 비율입니다. 높을수록 개수가 일정합니다.',nonempty_aligned_boundary_f1:`같은 개수의 비어 있지 않은 경계를 DTW 정렬 후 ±${D.tolerance}프레임 이내에서 비교합니다. 유효 쌍이 없으면 — 표시입니다.`,no_split_fraction:'경계가 하나도 검출되지 않은 에피소드의 비율입니다. 낮은 분산의 원인이 미분할인지 확인하세요.'};
function filtered(){const k=$('metric').value,q=$('search').value.toLowerCase().trim(),sort=$('sort').value;let t=D.tasks.filter(t=>!q||String(t.id)===q||t.name.toLowerCase().includes(q));const delta=t=>(t.metrics.power1[k]??0)-(t.metrics.power2[k]??0);t.sort((a,b)=>sort==='id'?a.id-b.id:sort==='delta'?delta(b)-delta(a):sort==='abs'?Math.abs(delta(b))-Math.abs(delta(a)):(b.metrics.power2[k]??-1)-(a.metrics.power2[k]??-1));return t}
function render(){const tasks=filtered(),k=$('metric').value,isPct=k.endsWith('fraction'),vf=isPct?pct:fmt,max=Math.max(.01,...tasks.flatMap(t=>names.map(n=>t.metrics[n][k]??0)))*1.05,W=1100,L=100,R=130,span=W-L-R,H=50+tasks.length*35;let svg=`<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Task별 power 비교">`;
for(let i=0;i<=5;i++){let x=L+span*i/5;svg+=`<line x1="${x}" y1="24" x2="${x}" y2="${H}" class="axis"/><text x="${x}" y="16" text-anchor="middle">${vf(max*i/5)}</text>`}
tasks.forEach((t,i)=>{let y=35+i*35;svg+=`<g class="barrow" data-task="${t.id}"><title>Task ${t.id}: ${esc(t.name)}</title><text x="85" y="${y+12}" text-anchor="end">Task ${t.id}</text>`;names.forEach((n,j)=>{const v=t.metrics[n][k];svg+=`<rect x="${L}" y="${y+j*13}" width="${valid(v)?Math.max(v===0?0:1,v/max*span):0}" height="10" rx="2" fill="${colors[j]}"/><text x="${L+(valid(v)?v/max*span:0)+6}" y="${y+j*13+9}">${vf(v)}</text>`});svg+='</g>'});$('taskchart').innerHTML=svg+'</svg>';$('metrichelp').textContent=helps[k];
$('tasktable').innerHTML=tasks.map(t=>`<tr data-task="${t.id}" style="cursor:pointer"><td>${t.id}</td><td class="name">${esc(t.name.replaceAll('_',' '))}</td>${['total_skills','mean_skill_count','skill_count_std','skill_count_variance','modal_skill_count_fraction','no_split_fraction','nonempty_aligned_boundary_f1','count_conditioned_nonempty_alignment_pairs'].map(k=>`<td>${pair(t.metrics,k,k.endsWith('fraction')?pct:k==='total_skills'||k.endsWith('_pairs')?v=>v:fmt)}</td>`).join('')}</tr>`).join('');document.querySelectorAll('[data-task]').forEach(el=>el.onclick=()=>{selectTask(Number(el.dataset.task));$('detail').scrollIntoView({behavior:'smooth'})});}
function scatter(){const max=Math.max(...D.tasks.flatMap(t=>names.map(n=>t.metrics[n].skill_count_variance)),.1)*1.1,L=52,T=15,S=330;let s=`<svg class="scatter" viewBox="0 0 420 410" role="img" aria-label="Task별 분산 산점도"><line class="axis" x1="${L}" y1="${T+S}" x2="${L+S}" y2="${T+S}"/><line class="axis" x1="${L}" y1="${T}" x2="${L}" y2="${T+S}"/><line stroke="#91a2b9" stroke-dasharray="5 5" x1="${L}" y1="${T+S}" x2="${L+S}" y2="${T}"/>`;
for(let i=0;i<=4;i++){const v=max*i/4;s+=`<text x="${L+S*i/4}" y="${T+S+22}" text-anchor="middle">${fmt(v,2)}</text><text x="${L-8}" y="${T+S-S*i/4+4}" text-anchor="end">${fmt(v,2)}</text>`}let wins=[0,0,0];D.tasks.forEach(t=>{const a=t.metrics.power2.skill_count_variance,b=t.metrics.power1.skill_count_variance;wins[Math.abs(a-b)<1e-10?2:a<b?0:1]++;s+=`<circle class="barrow" data-task="${t.id}" cx="${L+S*a/max}" cy="${T+S-S*b/max}" r="4.5" fill="${a<b?colors[0]:b<a?colors[1]:'#718096'}" opacity=".7"><title>Task ${t.id} · P2 ${fmt(a)} / P1 ${fmt(b)}</title></circle>`});s+=`<text x="210" y="400" text-anchor="middle">Power 2 분산 →</text><text transform="translate(13 180) rotate(-90)" text-anchor="middle">Power 1 분산 →</text></svg>`;$('scatter').innerHTML=s;$('wins').innerHTML=`분산이 더 작은 task: <span class="p2">P2 ${wins[0]}개</span> · <span class="p1">P1 ${wins[1]}개</span> · 동일 ${wins[2]}개`}
function selectTask(id){const t=D.tasks.find(t=>t.id===id);$('taskselect').value=id;$('tasktitle').textContent=id;$('taskname').textContent=t.name.replaceAll('_',' ');$('videolink').href=D.video_prefix+`together_task_${id}.html`;let bins=[...new Set(names.flatMap(n=>Object.keys(t.distributions[n]).map(Number)))].sort((a,b)=>a-b),s='<svg viewBox="0 0 540 260" style="width:100%;max-width:540px" role="img" aria-label="스킬 개수 분포">',bw=420/Math.max(bins.length,1);bins.forEach((b,i)=>{const x=65+i*bw;s+=`<text x="${x+bw/2}" y="238" text-anchor="middle">${b}개</text>`;names.forEach((n,j)=>{const v=t.distributions[n][b]??0,h=v/t.episodes.length*180;s+=`<rect x="${x+bw*.12+j*bw*.38}" y="${215-h}" width="${bw*.32}" height="${h}" fill="${colors[j]}" rx="3"/><text x="${x+bw*.28+j*bw*.38}" y="${208-h}" text-anchor="middle">${v}ep</text>`})});$('histogram').innerHTML=s+'</svg>';
const possible=t.episodes.length*(t.episodes.length-1)/2,fields=[['평균 개수','mean_skill_count',fmt],['분산','skill_count_variance',fmt],['표준편차','skill_count_std',fmt],['최빈 일치율','modal_skill_count_fraction',pct],['미분할 비율','no_split_fraction',pct],['경계 위치 F1','nonempty_aligned_boundary_f1',fmt],['비교 가능 쌍','count_conditioned_nonempty_alignment_pairs',v=>`${v} / ${possible}`]];$('detailstats').innerHTML='<table><thead><tr><th>지표</th><th class="p2">P2</th><th class="p1">P1</th></tr></thead><tbody>'+fields.map(([label,k,f])=>`<tr><td>${label}</td>${names.map((n,j)=>`<td class="p${j===0?2:1}">${f(t.metrics[n][k])}</td>`).join('')}</tr>`).join('')+'</tbody></table>';
$('strips').innerHTML=t.episodes.map(e=>`<tr><td>${e.id}</td><td>${e.frames}</td>${names.map((n,j)=>`<td><div class="ep">${e.cuts[n].length+1}개 스킬 · 경계 ${e.cuts[n].join(', ')||'없음'}</div><div class="strip ${j?'p1bg':''}">${e.cuts[n].map(c=>`<span class="cut" title="frame ${c}" style="left:${100*c/e.frames}%"></span>`).join('')}</div></td>`).join('')}</tr>`).join('');}
$('taskselect').innerHTML=D.tasks.map(t=>`<option value="${t.id}">Task ${t.id}</option>`).join('');$('taskselect').onchange=()=>selectTask(Number($('taskselect').value));['metric','sort','search'].forEach(id=>$(id).addEventListener(id==='search'?'input':'change',render));
$('download').onclick=()=>{const keys=['episodes','total_skills','mean_skill_count','skill_count_std','skill_count_variance','modal_skill_count_fraction','no_split_fraction','nonempty_aligned_boundary_f1','count_conditioned_nonempty_alignment_pairs'],rows=[['task_id','task_name','power',...keys],...D.tasks.flatMap(t=>names.map(n=>[t.id,t.name,n,...keys.map(k=>t.metrics[n][k]??'')]))],text='\ufeff'+rows.map(row=>row.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(',')).join('\r\n'),url=URL.createObjectURL(new Blob([text],{type:'text/csv;charset=utf-8'})),a=document.createElement('a');a.href=url;a.download='libero_sbd_power2_vs_power1.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
scatter();render();selectTask(D.tasks[0].id);
</script></body></html>'''


def load_task_names(path):
    tree = ast.parse(path.read_text())
    task_map = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "libero_task_map" for t in n.targets))
    return dict(enumerate(task_map["libero_90"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-map", type=Path)
    parser.add_argument("--video-prefix", default="src/players/")
    args = parser.parse_args()
    task_names = None
    if args.task_map:
        task_names = load_task_names(args.task_map)
    data = write_analysis(args.inputs, args.output, task_names=task_names, video_prefix=args.video_prefix)
    print(json.dumps(dict(output=str(args.output), tasks=len(data["tasks"]), episodes=data["n_episodes"],
                          overall=data["overall"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
