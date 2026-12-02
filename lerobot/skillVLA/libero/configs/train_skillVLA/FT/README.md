# SkillVLA FT

VSA와 Predictor는 [`newtask_ft_common_config.yaml`](newtask_ft_common_config.yaml)의
데이터 선택과 각 PT 체크포인트를 사용해 독립적으로 FT합니다.

| Component | Config | Launcher | Output |
| --- | --- | --- | --- |
| VSA | `VSA/vsa_ft_config.yaml` | `VSA/submit_train.sh` | `outputs_root/skillVLA_FT/VSA/<run>` |
| Predictor | `Predictor/predictor_ft_config.yaml` | `Predictor/submit_train.sh` | `outputs_root/skillVLA_FT/Predictor/<run>` |

현재 VSA는 내장 termination reader를 사용합니다. 별도 Terminator 학습과 Joint FT
진입점은 제거했습니다. 기존 체크포인트와 평가 결과는 유지하며, 과거 모델의 평가도
저장된 계약대로 지원합니다. Predictor 공통 코드는 `../PT/src/auxiliary/`에 있습니다.
`NEWTASK_FT_DRY_RUN=1 VSA/submit_train.sh` 또는
`SKILL_AUX_DRY_RUN=1 Predictor/submit_train.sh`로 제출 전 설정을 확인합니다.

## Original pi05 · VSA · Predictor 동시 FT

FT 폴더에서 `./run_parallel.sh --plan`으로 검증하고 `./run_parallel.sh`로
선택 데이터 준비부터 시작합니다. `dataset.prepare_selected: true`이면 선택한 ep만
추출하고 선택한 PCA/평균 기준으로 SBD·FSQ 라벨을 빌드한 뒤, 켜둔 모델의 기존 제출 스크립트를 호출합니다.
같은 ep 선택·PCA·평균 기준으로 만든 raw 데이터와 라벨이 이미 준비돼 있으면,
저장된 provenance와 실제 파일을 CPU에서 검증한 뒤 GPU 준비 잡 없이 켜둔 학습만 제출합니다.
준비가 덜 된 경우에만 `selected_data_build.target`으로 GPU 빌드를 요청합니다.
자동 평가는 실행하지 않습니다. `false`이면 기존처럼 이미 빌드된 데이터에서 ep만 선택합니다.

공통 YAML에서 다음을 선택합니다.

- `dataset`: 세 모델이 사용할 원본 데이터와 task별 에피소드 선택.
  `source: libero_10_full_full`, `prepare_selected: true`, `n_episodes: 1`을 기본으로 사용합니다.
  original pi05는 추출한 raw 데이터를, VSA/Predictor는 그 데이터로 새로 빌드한 라벨을 읽습니다.
- `dataset.pca_source: ft` / `dataset.mean_source: pt`가 기본입니다. 각각 `pt | ft`를
  독립적으로 선택합니다. `ft` PCA/평균은 선택한 FT ep 전체에서 계산하며,
  `pt`는 기존 PT 빌드의 PCA/평균을 재사용합니다. `prepare_selected: true`에 적용됩니다.
- `warm_start.pi05_checkpoint`: original pi05의 `{run, checkpoint}`.
  PT 저장 루트만 다르면 이 selector 안에 `outputs_root`를 추가합니다.
- `warm_start.vsa_checkpoint`, `warm_start.predictor_checkpoint`: 각 SkillVLA 출발점.
- `parallel_training.<pi05|vsa|predictor>.enabled`: `false`이면 해당 모델의 recipe 준비,
  PT 체크포인트 검사와 학습 제출을 제외합니다. 생략하면 `true`이며, 최소 한 모델은 켜야 합니다.
  같은 조합 ID·PCA/평균·라벨 설정으로 이미 학습한 pi05/Predictor는 끄고 VSA만 학습할 수 있습니다.
- `parallel_training.<pi05|vsa|predictor>.target`: 기존 GPU 할당 번호, `yonsei`,
  `runpod`, 또는 서버 설정으로 새 Slurm 할당을 받는 `slurm`.
  선택 사항인 `slurm` mapping은 해당 component의 CPU/RAM/GRES를 덮어씁니다.
- `parallel_training.<pi05|vsa|predictor>.gradient_checkpointing`: 모델별 `true/false`.
  지정하면 해당 component의 `training.gradient_checkpointing`을 덮어쓰고,
  생략하면 기존 component 값을 유지합니다. 부분별 native mapping도 그대로 지정할 수 있습니다.
  pi05는 `{llm: true, vision: false, expert: false}`, VSA는
  `{vlm: true, vision: false, action_expert: false, skill_planner: false}`,
  Predictor는 `{llm: true, vision: false}` 형식입니다. mapping을 지정하면 그 설정 전체를 적용합니다.
- `selected_data_build.target`: 데이터 준비와 GPU 빌드에 사용할 랩서버 Slurm 할당 번호,
  또는 새 할당을 받는 `slurm`. 세 FT 대상 GPU와 독립적이며, FT는 Yonsei로 제출해도 됩니다.

예를 들어 task마다 두 번째 에피소드 하나를 사용하려면 전체 원본 source를 지정하고
`episode_ids: [[1], [1], [1], [1], [1], [1], [1], [1], [1], [1]]`로 설정합니다.
첫 에피소드 하나씩은 `episode_ids: []`, `n_episodes: 1`입니다.
미리 소수 에피소드로 만든 `full_3` 등에서는 그 subset 안의 순번이므로
서로 다른 원본 에피소드를 실험할 때는 전체 원본을 사용하는 편이 명확합니다.
각 task에 서로 다른 번호를 지정할 수 있습니다. 현재 자동 재빌드는 선택한 task당 정확히 1ep만 지원합니다.

```yaml
parallel_training:
  pi05: {enabled: false, target: yonsei, gradient_checkpointing: false}
  vsa: {enabled: true, target: yonsei, gradient_checkpointing: true}
  predictor: {enabled: false, target: yonsei, gradient_checkpointing: true}
```

준비 전 PT 체크포인트·선택 ep·빌드 recipe를 검증합니다. 원본 전체에서 ep를 고른 후
`libero_10_selected_ep1_<hash>`라는 raw subset을 원자적으로 생성하며,
hash는 원본 신호·ep 조합·빌드 recipe·FSQ 메타데이터를 반영합니다. PCA와 SBD 평균은
위 두 source 선택을 따릅니다. 기존 build YAML의 DP/FSQ 표준 설정을 계승합니다.
자동 준비 모드에서는 `dataset.run`의 FSQ/grounding 계열을 유지하며,
`mean_source: pt/ft`에 따라 `ft/ft_own`, `pca_source: pt`이면 `_pcapt`를 자동 적용합니다.
따라서 두 source만 바꾸면 되고, run 이름을 별도로 수정할 필요는 없습니다.

빌드 성공 후 켜둔 모델의 native resolver로 전체 FT 계약을 다시 검증합니다. 에피소드 IDs와
frame/action/state 신호가 일치해야 FT를 제출합니다. Original pi05와 VSA PT의
XYZ grounding도 SkillVLA 데이터 계약과 대조합니다. UV-only Predictor는 별도
grounding 옵션 없이 VSA와 같은 빌드를 사용합니다.
SkillVLA의 사전 grounding과 original pi05의 runtime grounding을 같은 좌표로 대조합니다.
pi05의 `normalization_stats: ft`도 선택한 에피소드만으로 state/action 통계를 계산합니다.
`pt` 및 resume에서는 기존 체크포인트 통계를 유지합니다.

각 모델의 batch/LR/schedule은 기존 component YAML을 따릅니다. Gradient checkpointing은
common의 모델별 값을 우선하고, 생략하면 기존 component YAML을 따릅니다.
`run.common_suffix`는 동시 제출 시 original pi05에도 적용됩니다.
에피소드 선택 수/명시적 선택 hash는 세 출력 이름에 반영되므로 다른 선택과 구분됩니다.
출력 그룹은 기존 `pi05_FT`, `skillVLA_FT/VSA`, `skillVLA_FT/Predictor` 그대로입니다.
자동 준비 모드에서는 subset 이름의 hash가 출력 이름에 반영됩니다. 같은 선택과 recipe는
검증된 데이터를 재사용하고, 다른 조합은 raw 데이터·PCA·라벨·학습 출력을 분리합니다.

데이터만 먼저 준비하려면 `./run_parallel.sh --prepare-only`를 사용합니다.
준비 완료 후 기존 `VSA/submit_train.sh`, `Predictor/submit_train.sh`를 개별 실행해도
공통 YAML의 선택에 해당하는 완성된 빌드로 자동 연결됩니다. 준비가 안 된 경우에는
명령 안내와 함께 중단합니다. Original pi05의 개별 submitter는 기존 pi05 FT YAML을 따릅니다.

활성 recipe/global/server 설정, 원본 에피소드 매핑, 출력 경로와 제출 로그를
`.parallel_runs/<실행 시각-ID>/`에 고정 저장합니다. `--plan`은 이 기록만 만들고
실제 GPU나 원격 Pod를 제출하지 않습니다. 일부 제출이 실패하면 nonzero로 종료하고
`submission_results.json`에 각 결과와 로그를 남깁니다. 성공한 제출은 자동 취소하지 않습니다.
원격 전송·자원 할당은 기존 launcher의 동작을 그대로 따르며, RunPod도 기존 지원 범위와
`servers/runpod.yaml`의 GPU 수 제한을 제출 전에 확인합니다.
선택 데이터 준비 상태는 `preparation_status.json`, GPU 준비 job의 로그는
`prepare_*.out/err`, FT 제출 결과는 `training/submission_results.json`에 남습니다.
데이터 준비·PCA·라벨 빌드 실패 시 FT를 제출하지 않으며 자동 재제출하지 않습니다.
학습용 세 YAML도 준비 job을 제출하기 전에 복사하므로 대기 중 수정의 영향을 받지 않습니다.

VSA는 GT skill·spatial target으로 학습하므로 Predictor와 동시에 학습할 수 있습니다.
Transition randomization은 각 모델의 PT 체크포인트에서 상속하며, VSA는 일반 프레임 샘플링으로
학습합니다. 공통 trainer는 W&B에 checkpoint weights를 올리지 않습니다.

## Dataset requirements

`./visualize_sbd.sh`는 총 `dataset.n_combinations`개 조합을 보여줍니다.
**1번은 각 task의 첫 번째 에피소드(순번 0) 조합으로 고정**하고, 나머지는
`dataset.combination_seed`로 task당 1ep씩 무작위 선택합니다. 기준 조합도 총 개수에 포함하므로
`n_combinations: 5`이면 기준 1개와 랜덤 4개입니다. 각 조합은 별도로 추출·빌드하며,
`pca_source: ft`이면 **그 조합의 ep들만**으로 PCA를 계산합니다.
`mean_source: pt`는 PT 평균을 재사용하고, `ft`는 그 조합 전체의 평균을 계산합니다.
HTML에서 조합마다 task 영상과 SBD/FSQ 그래프를 가로 휠 또는 좌우 방향키로 봅니다.

번호는 1부터 시작합니다. 같은 source와 seed면 같은 번호가 같은 ep들을 가리키며,
`n_combinations`를 늘려도 기존 번호는 유지됩니다. seed를 바꿔도 1번은 고정이며,
나머지 랜덤 조합이 바뀝니다. source를 바꾸면 해당 source의 에피소드들로 선택합니다.
마음에 드는 조합이 3번이면 공통 YAML에 `combination_id: [3]`을 지정한 뒤 기존
FT 제출 스크립트를 실행합니다. 이 선택은 수동 `episode_ids`/`n_episodes`보다 우선하며,
미리보기와 동일한 raw subset·PCA·라벨을 사용합니다. 한 번에 조합 번호 하나를 선택합니다.
`combination_id: []`는 기존 수동 ep 선택을 유지합니다. 미리보기는 FT를 제출하지 않습니다.

`./visualize_sbd.sh --target`은 실제 학습용 선택을 따릅니다. 자동 준비 모드에서는
선택한 ep만 추출한 subset의 PCA/평균 기준과 라벨을 그대로 보여줍니다.
현재 task당 1ep 설정이라면 task마다 하나씩 총 10ep를 표시합니다.
`--selected-episodes`는 `--target`의 별칭입니다. `--all-episodes`는 학습용 선택을 무시하고
source 전체를 보여주며, 이 경우 FT PCA/평균도 source 전체로 계산합니다.

완성된 빌드가 있으면 CPU에서 바로 HTML을 만듭니다. 없으면 한 GPU job에서 필요한
raw subset 준비 → 네이티브 DP/SBD/FSQ·SkillVLA 빌드 → HTML 생성을 순서대로 진행합니다.
FT 학습은 제출하지 않습니다. 실패 시 중단하며 자동 재제출하지 않습니다.

```bash
./visualize_sbd.sh --target --75793  # 기존 Slurm GPU 할당에서 준비
./visualize_sbd.sh --target --yonsei # 연세로 입력 전송·빌드·HTML 생성, 결과 자동 수집
./visualize_sbd.sh --yonsei          # 랜덤 조합들을 연세에서 순차 준비
./visualize_sbd.sh --all-episodes    # source 전체 미리보기
./visualize_sbd.sh --target --dry-run # 검사만, GPU 제출/HTML 생성 안 함
```

GPU 옵션을 생략하면 `selected_data_build.target`을 사용합니다. 연세에서는 해당 서버의
Slurm profile로 새 할당을 요청합니다. `--no-build`는 자동 준비를 끄고 저장된 결과만 요구합니다.
빌드·HTML 진행 기록은 `.parallel_runs/preview-*/preparation_status.json`,
랜덤 조합은 `.parallel_runs/combinations-*/preparation_status.json`에 남습니다.

과거 여러 빌드를 나란히 비교하려면 `--compare-builds`를 추가합니다. 이때만
`sbd_preview.builds` 목록을 사용하며 비교 대상들은 미리 빌드되어 있어야 합니다.
원본 episode provenance로 정렬하고, 옛 subset에 없는 ep는 누락으로 표시합니다.
영상과 SBD/FSQ 타임라인은 동기화되며 타임라인 클릭으로 해당 프레임에 이동합니다.
HTML은 `FT/outputs/sbd_preview_*` 또는 `FT/outputs/sbd_combinations_*` 아래에 저장합니다.
조합 HTML은 각 `combination_*/` 아래에 영상·SVG를 함께 보관합니다.

With `prepare_selected: false`, LIBERO can build `libero_10_full_full` once and select training episodes in
`newtask_ft_common_config.yaml`. With `dataset.episode_selection: per_task`,
`n_episodes: 1` selects the first episode in each task, ordered by the dataset's
episode IDs. `n_episodes: all` uses the full build. A nonempty nested
`episode_ids` overrides the count: one inner list per task in ascending
`task_index` order, containing **zero-based positions within that task**.
For example, `[[0, 2], [1]]` selects the first and third episodes of the first
task and the second episode of the next task; `[]` skips that task. Missing
task lists and unavailable positions fail before submission. VSA and Predictor receive the same resolved global episode IDs. Output names add
`_ep<N>_pertask`, where N is the count per task (1 per task gives `_ep1_pertask`).
Explicit nested selections use `_epselect_pertask_ids<hash>` because counts can
differ between tasks. MimicGen's default
`global` selection continues to use a flat list of global episode IDs.

In that existing-build mode the configured source/run must already have a complete SkillVLA build;
episode selection does not rebuild PCA. With `prepare_selected: true`, the launcher instead
builds the selected 1ep/task corpus as described above. Use the same segmentation and PT
normalization statistics when comparing this selection with `libero_10_full_1`.

* Source checkpoints are named as `{run, checkpoint}` in the shared YAML and located automatically.
* Labeled by the same FSQ model as the source checkpoints. This is verified
  from `fsq_source.json` on both sides; the checkpoints' `skill_code_space_id`
  is then kept even though the new run tag differs.
* Same FSQ levels, state/action dimensions, and `proprio_grounding`.
* 세 VSA 모델 모두 `skill_focus_uv.npz`가 필요합니다
  (`focus_uv.enabled=true`로 빌드).

## VSA: 세 가지 Term bottleneck 모델의 FT

`VSA/vsa_ft_config.yaml` 하나로 PT의 세 모델을 모두 FT합니다.
`newtask_ft_common_config.yaml`의 `warm_start.vsa_checkpoint`에서
`termbn_detach`, `termbn_detach_topcrop1p1_gripaction`, `termbn_detach_gripaction`
중 원하는 PT run과 checkpoint를 선택합니다.

Architecture, 9+9 split, detach termination reader, Top crop 설정,
full-skill gripper 표현(8D proprio / 7D action), normalization 통계와
loss coefficient는 선택한 PT 체크포인트에서 상속합니다.
FT YAML에서 이를 다시 정의하지 않습니다. 결과 폴더에는 원본 PT run의
식별자가 유지되며, 긴 이름은 기존 규칙에 따라 일부를 hash로 줄입니다.

현재 adaptation 설정:

- `freeze_expert: true`: Expert 전 층·Action I/O·full-skill head를 동결합니다.
- `skill_flow_loss: true`: full-skill loss의 gradient는 동결된 Expert를 통과해
  학습 가능한 visual bridge·bottleneck·VLM으로 전달됩니다.
- `visual_aux_loss: true`: 기존 Top/Wrist/XYZ auxiliary supervision을 유지합니다.
- `termination_loss: true`: 독립된 detach termination reader를 함께 FT합니다.
  false이면 termination supervision을 끄며 출력 이름에 `_notermloss`를 붙입니다.

VLM과 vision encoder는 학습하며, 별도의 DINO 선택이나 LR-scale 옵션은
현재 VSA YAML에 노출하지 않습니다. Gradient checkpointing은
`vlm`, `vision`, `action_expert`로 각각 설정합니다.

데이터와 task별 episode 선택은 공통 YAML을 따릅니다.
Transition randomization의 범위·분포·gripper 보존은 각 warm-start 체크포인트에서
상속하고, FT 데이터셋의 사전 계산 범위 안인지 제출 전에 검증합니다.
VSA는 표준 프레임 샘플링을 사용합니다.
저장 경로와 서버 선택은 global config를 따릅니다.

```bash
cd lerobot/skillVLA/libero/configs/train_skillVLA/FT/VSA
./submit_train.sh
# 기존 할당 사용: ./submit_train.sh --JOB_ID
# 연세 서버 사용: ./submit_train.sh --yonsei
```

총 20k steps, 최신 체크포인트 1개와 `[3000, 5000, 10000, 20000]`을 보관합니다.
20k 종료까지 해당 보호 step에서도 저장하며, 완료된 저장을 확인한 뒤 이전
일반 체크포인트를 정리합니다. 재실행 시 기존 `last`의 optimizer·RNG도 복원합니다.

## Predictor

`Predictor/submit_train.sh`는 `../PT/src/auxiliary/submit_auxiliary.sh`를 사용합니다.
PT 구조·정규화 통계를 선택한 Predictor 체크포인트에서 상속하고, 데이터와 episode
선택은 공통 YAML을 따릅니다. `warm_start.predictor_checkpoint`에 여러 체크포인트를
지정하면 한 GPU에서 독립적인 FT를 병렬 실행합니다. VSA는 이 Predictor 선택을 무시합니다.
각 모델의 batch·worker 수는 component YAML에서 정하며, GPU·CPU·메모리는 합산해 확보합니다.

## Evaluation

`eval/ft_eval_config.yaml` 하나에서 VSA/Predictor checkpoint와 평가 조건을 선택하고
`eval/submit_eval.sh`를 실행합니다. 현재 세 VSA 모델은 `advance_mode: own`으로
내장 termination 확률을 사용합니다. 기존 외부 Terminator 또는 Joint checkpoint를
읽는 평가 코드는 과거 결과 재현을 위해 유지합니다.
