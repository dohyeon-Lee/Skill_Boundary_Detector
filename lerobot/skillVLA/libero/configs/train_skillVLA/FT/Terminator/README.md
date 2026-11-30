# Frozen VSA + integrated Term

기존 외장 Term 분리형 VSA를 그대로 두고, 통합형과 동일한 detached
layerwise termination bottleneck(8 tokens, width 256, VLM의 18개 층을 읽음)과
head만 추가 학습한다. VLM·Action Expert·VSA bottleneck·full-skill head·visual
auxiliary head를 모두 고정하며, 원본 checkpoint에는 쓰지 않는다.

`terminator_ft_config.yaml` 하나에서 선택한다.

- `pt_then_ft`: **선택한 FT VSA를 두 단계 내내 고정**한다. PT 데이터로 새 Term을
  학습한 뒤, 그 Term 가중치를 FT 단계로 가져온다. 단계 사이 optimizer는 새로
  시작하고, 각 단계가 중단되면 해당 단계의 optimizer/RNG까지 복구한다.
- `ft_only`: 같은 VSA에 새 Term을 붙여 FT 데이터만으로 처음부터 학습한다.

기본값은 기존 66% 평가의 VSA FT5K, 표준 LIBERO-90 PT 데이터, 그리고
LIBERO-10 task당 1ep FT 데이터다. `datasets.ft`의 source/run/n_episodes와
episode_ids로 변경할 수 있다. 기존 VSA/Predictor common YAML과 독립적이다.
Transition randomization, gripper 표현, camera/UV 설정, 정규화 통계는 VSA의
checkpoint를 상속한다. Term의 GT endpoint, 과거 skill의 post-end 조건, 마지막
프레임 가중치는 기존 통합형과 같은 dataset/objective 코드를 사용한다.
`gradient_checkpointing: true`로 바꾸면 고정 VLM이 아니라 새 Term reader의
activation만 재계산한다.

```bash
./submit_train.sh --JOB_ID
# 또는 새 할당 / Yonsei
./submit_train.sh
./submit_train.sh --yonsei
```

제출 전 구성만 확인하기:

```bash
../../../../../../../.venv/bin/python src/config.py
SKILL_TERMINATOR_DRY_RUN=1 ./submit_train.sh
```

저장 루트는 global 설정을 따른다. 각 checkpoint에는 **새 Term 가중치만**
들어간다. 고정 VSA의 경로와 SHA256을 `termination_adapter.json`에 기록하고,
평가/이어학습 로더가 원본 VSA와 Term을 합쳐 복원한다. 원본 VSA는 계속 보관해야
하며, 다른 원본이나 누락된 가중치는 조합하지 않고 오류로 처리한다.
optimizer/scheduler/RNG와 정규화 processor는 체크포인트마다 별도로 저장한다.
출력 위치는 `<outputs_root>/skillVLA_FT/VSA/` 아래
`separate_vsa5k_termbn_<training_mode>_<recipe hash>_pt` 및 `_ft`다.
원래 VSA와 구조명/revision은 그대로이고, 저장 config의
`termination_only_training: true`가 추가 분기를 복원한다. recipe와 source/data
선택 기록은 `<outputs_root>/skillVLA_FT/Terminator/<run>/retrofit_recipe.json`에
남긴다. 원본 모델과 새 실험의 출력은 겹치지 않는다.

일반 FT 평가 YAML의 `vsa_dir`에 새 `_ft` run 이름과 원하는 checkpoint를
선택하면 된다. 외장 `terminator_dir`는 비우고, 기존 Predictor는 그대로
선택한다. 평가 코드는 checkpoint의 `vlm_termination_enabled: true`를 읽어
추가된 Term을 사용한다. 비교 기준은 기존 66%와 같은 r5·th0.3으로 둘 수 있다.

현재 경로는 pi0.5의 기존 nonproprio dual-bottleneck VSA를 대상으로 한다.
이 폴더를 다시 만든 것은 외장 DinoS Term 학습 경로를 복원한 것이 아니라,
고정 VSA에 현재 통합 Term을 추가하는 비교 실험을 위한 것이다.
