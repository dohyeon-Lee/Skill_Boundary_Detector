#!/usr/bin/env python3
"""Audit recorded task 5/6 traces. Reads saved evaluations; performs no inference."""
from pathlib import Path
from collections import Counter
from urllib.parse import quote
import csv
import html
import json
import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]/'outputs/r5_th0.3'
OUT=ROOT/'together_ft5k/analysis'
RUNS=[('separate', 'Separate + external Term1 (66%)','term_separate/ft5k_pred20k_sr66'),
      ('nogrip_ext','NoGrip + external Term1 (56%)','term_nogrip/ft5k_pred20k_extTerm1_sr56'),
      ('nogrip_own','NoGrip + own Term (61%)','term_nogrip/ft5k_pred20k_sr61'),
      ('grip_own','Grip + own Term (53%)','term_grip/ft5k_pred20k_sr53')]
OUT.mkdir(parents=True,exist_ok=True)
def link(p):return quote(os.path.relpath(p,OUT),safe='/')
records={};rows=[];summaries=[];loaded={};initial={}
for short,name,relative in RUNS:
 root=ROOT/relative; loaded[short]={}
 metrics=next(iter(json.loads((root/'metrics/eval_info_merged.json').read_text()).values()))
 sr={r['task_id']:r['metrics']['pc_success'] for r in metrics['per_task']}
 signature=json.loads(next((root/'metrics/panel_cache').rglob('*.json')).read_text())['signature']
 for task in [5,6]:
  path=next((root/'panels').glob(f'*/skill_html/libero_10_task{task:02}/skill_trace.html'))
  trace=json.JSONDecoder().raw_decode(path.read_text().split('const DATA =',1)[1].lstrip())[0]
  loaded[short][task]=(path,trace)
  eps=trace['episodes'];first3=Counter(tuple(s['token'] for s in e['skills'][:3]) for e in eps)
  summaries.append(dict(run=short,name=name,task=task,sr=sr[task],first3={','.join(map(str,k)):v for k,v in first3.items()},
    first_transition_steps=[e['skills'][1]['start_t'] for e in eps],five_step_segments=sum(s['skill_length']==5 for e in eps for s in e['skills']),
    trace=link(path)))
  for e in eps:
   item=dict(run=short,task=task,episode=e['episode_index'],success=e['success'],skills=[{k:s[k] for k in ['token','start_t','end_t','skill_length']} for s in e['skills']])
   records[(short,task,e['episode_index'])]=item
   rows.append(dict(run=short,task=task,episode=e['episode_index'],success=e['success'],sequence=' '.join(f"{s['token']}@{s['start_t']}-{s['end_t']}" for s in e['skills'])))
   initial[(short,task,e['episode_index'])]=np.asarray(Image.open(path.parent/'assets'/e['skills'][0]['start']).convert('RGB'))

checks=[]
for short,_,_ in RUNS[1:]:
 same_images=sum(np.array_equal(initial[('separate',t,e)],initial[(short,t,e)]) for t in [5,6] for e in range(10))
 same_first=sum(records[('separate',t,e)]['skills'][0]['token']==records[(short,t,e)]['skills'][0]['token'] for t in [5,6] for e in range(10))
 checks.append(dict(run=short,initial_thumbnail_identical=same_images,initial_skill_identical=same_first,total=20))
assert all(c['initial_thumbnail_identical']==20 and c['initial_skill_identical']==20 for c in checks)
with (OUT/'task56_sequences.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(OUT/'task56_analysis.json').write_text(json.dumps(dict(summaries=summaries,initial_checks=checks,episodes=list(records.values())),indent=2))

fig,axes=plt.subplots(2,1,figsize=(15,7),constrained_layout=True)
colors=plt.get_cmap('tab20')
for ax,task in zip(axes,[5,6]):
 for i,(short,name,_) in enumerate(RUNS):
  e=records[(short,task,0)];y=3-i
  for j,s in enumerate(e['skills']):
   end=e['skills'][j+1]['start_t'] if j+1<len(e['skills']) else s['end_t']
   width=max(1,end-s['start_t']);ax.broken_barh([(s['start_t'],width)],(y-.3,.6),facecolors=colors(s['token']%20),edgecolors='white',linewidth=.5)
   if width>=18:ax.text(s['start_t']+width/2,y,str(s['token']),ha='center',va='center',fontsize=11,weight='bold')
  ax.text(525,y,'SUCCESS' if e['success'] else 'FAIL',va='center',color='#16804a' if e['success'] else '#bf3535',weight='bold')
 ax.set_yticks(range(4),[x[1] for x in RUNS[::-1]]);ax.set_xlim(0,590);ax.set_ylim(-.6,3.6);ax.set_xticks(range(0,521,50));ax.grid(axis='x',alpha=.25);ax.set_axisbelow(True);ax.set_title(f'Task {task} / episode 0 — executed skill tokens (numbers = codebook ID)',loc='left',fontsize=13);ax.set_xlabel('Executed rollout step (not seconds)')
fig.savefig(OUT/'task56_ep0_timeline.png',dpi=150);plt.close(fig)

parts=['''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Task 5·6 분석</title><style>:root{color-scheme:dark;font:16px/1.75 system-ui;background:#111923;color:#e5edf7}main{max-width:1400px;margin:auto;padding:26px}h1,h2,p{text-align:center}table{border-collapse:collapse;width:100%;margin:24px auto}td,th{border-bottom:1px solid #3a4b60;padding:10px;text-align:center}img{width:100%;height:auto}a{color:#86d7e6}section{padding:14px 20px;margin:20px 0;background:#192536;border-radius:12px}.scroll{overflow:auto}.small{font-size:14px;color:#afc1d5}details{margin:20px 0}code{color:#bde4ed}li{margin:9px 0}</style><main><h1>Task 5·6 실패 분석</h1><p><a href="../index.html">4개 영상 동시 비교로 돌아가기</a></p><p>VSA FT5K · Predictor FT20K · replan 5 · th 0.3 · task당 10회</p><section><h2>확인된 사실</h2><ul><li>Task 5(책을 caddy 뒤쪽 칸에 넣기), task 6(흰 머그를 접시에 놓고 푸딩을 접시 오른쪽에 놓기).</li><li>네 모델의 task 5·6 총 20개 시작 thumbnail이 픽셀 단위로 동일하며 첫 스킬 코드도 모두 같다. 전체 simulator state/wrist image 동일성까지 증명하는 자료는 아니다.</li><li>Task 5는 네 모델 모두 10/10회 <code>6 → 20 → 4</code>로 시작한다. 성공률 차이를 초기 스킬 분류 오류만으로 설명할 수 없다.</li><li>Task 6 episode 0은 첫 스킬 5 이후 분리형이 step 34에 18을, nogrip 외부·내장이 step 39에 19를 고른다. 영상 step 20·32에서 팔 위치가 먼저 달라져 있다. 서로 다른 관측·전환 시점에서 Predictor를 호출한 비교다.</li><li>코드 19도 분리형 episode 5·6과 nogrip 외부 episode 2에서 성공했다. 다른 토큰을 즉시 ‘틀린 토큰’으로 분류하면 안 된다.</li></ul></section><div class="scroll"><table><tr><th>모델</th><th>Task 5</th><th>Task 6</th><th>두 task 성공 합계 / 20</th></tr>''']
for short,name,_ in RUNS:
 vals=[next(s['sr'] for s in summaries if s['run']==short and s['task']==t) for t in [5,6]]
 parts.append(f'<tr><td>{html.escape(name)}</td><td>{vals[0]:g}%</td><td>{vals[1]:g}%</td><td>{sum(vals)/10:g}</td></tr>')
parts.append('''</table></div><p>nogrip 두 경우 모두 이 두 task에서 분리형 대비 12/20회 덜 성공했다. 나머지 8개 task는 외부 Term 조합이 순증 2회, 내장 조합이 순증 7회여서 전체 차이는 각각 −10%p·−5%p다.</p><img src="task56_ep0_timeline.png" alt="Task 5, 6 episode 0의 네 모델 스킬 타임라인"><section><h2>종료 신호에서 보이는 차이</h2><ul><li>Task 5 ep0: 분리형 6→20→4 전환 step은 48·172, nogrip 외부는 54·254, 내장은 52·168. 외부 Term 사용 시 token 20에서 200 step 동안 최대 종료확률이 0.0486으로 threshold 0.3에 도달하지 못하고 길이 제한으로 전환했다.</li><li>Task 6 ep0: nogrip 외부 token 13은 122→322로 200 step 제한에 걸렸고 최대 종료확률 0.0446. 내장은 117→298 후 token 2→5→20→4로 진행했다. 분리형은 109→165 후 token 10으로 진행했다.</li><li>nogrip 내장에서는 두 task 합계 120개의 길이 5 step 구간이 기록됐다(분리형 0, 외부 2). 같은 토큰 재선택을 거부한 기록도 있다. 후반의 전환 진동은 확인되지만, 물체 상태가 이미 달라진 결과인지 종료기 자체가 원인인지는 이 기록만으로 분리할 수 없다.</li></ul></section><section><h2>해석과 한계</h2><ul><li>가장 강하게 지지되는 경로는 <b>같은 첫 입력·skill → 서로 다른 VSA 동작 → 전환 시점과 카메라 관측 차이 → Predictor의 다음 skill·UV 및 이후 행동 차이</b>다. mode2 Predictor에는 이전 실행 스킬도 들어가므로 한 번 코드가 갈라지면 이후 입력 이력도 달라진다.</li><li>동일 외부 Term1로 바꿔도 분리형 66%를 복구하지 못했다. 따라서 ‘내장 Term만 교체하면 같은 성능’이라고 결론 내릴 수 없다. VSA/PT 체크포인트가 서로 다른 독립 학습 결과라는 점이 남는다. detach는 termination loss의 직접 역전파를 막지만 서로 다른 PT/FT 학습을 수치적으로 동일하게 만들지는 않는다.</li><li>두 FT의 optimizer, 실제 warmup-constant scheduler, 학습 데이터 ID, 저장 정규화 tensor는 같다. policy config의 decay_steps 50K/20K 차이는 실제 constant scheduler의 decay 차이를 뜻하지 않는다. 시각화 형식과 평가 실행 시점·코드 버전은 달라 완전히 통제된 재현 실험은 아니다.</li><li>이 기록에는 Predictor logits·정확한 UV 원시값·전체 simulator state·첫 action chunk 수치가 없다. 현재 자료로 ‘동일 입력에서 Predictor 구현이 달라졌다’거나 ‘종료 loss가 VSA를 훼손했다’를 확정할 수 없다.</li></ul><p><b>다음 실험:</b> 동일 simulator state·skill·UV·action noise로 두 VSA의 첫 action chunk를 비교하고, 같은 고정 관측을 두 평가 경로의 Predictor에 넣어 logits/UV가 일치하는지 검사한다. 이 순서면 행동 차이와 Predictor 경로 차이를 분리할 수 있다.</p></section><h2>실제 스킬 경계의 상태</h2><p class="small">같은 스킬 순번의 시작/종료 이미지다. 종료 시점은 모델마다 달라 같은 step 비교는 아니다.</p><img src="task5_ep0_skill_states.png" alt="Task 5 episode 0 skill 경계 상태"><img src="task6_ep0_skill_states.png" alt="Task 6 episode 0 skill 경계 상태"><h2>첫 전환 전의 비교</h2><img src="task6_ep0_early.png" alt="Task 6 episode 0 step 0,20,32 영상"><details><summary>20개 episode별 스킬 전환 기록 보기</summary><div class="scroll"><table><tr><th>Task</th><th>Episode</th>''')
for _,name,_ in RUNS:parts.append('<th>'+html.escape(name)+'</th>')
parts.append('</tr>')
for task in [5,6]:
 for ep in range(10):
  parts.append(f'<tr><td>{task}</td><td>{ep}</td>')
  for short,_,_ in RUNS:
   r=records[(short,task,ep)];seq=' → '.join(f"{s['token']}@{s['start_t']}" for s in r['skills'])
   parts.append(f'<td>{"성공" if r["success"] else "실패"}<br><small>{seq}</small></td>')
  parts.append('</tr>')
parts.append('</table></div></details><p><a href="task56_sequences.csv">전체 전환 기록 CSV</a> · <a href="task56_analysis.json">분석 수치 JSON</a></p></main></html>')
(OUT/'index.html').write_text(''.join(parts))
print(OUT/'index.html')
