# Newterm: 앞 9개 Expert 동결, 뒤 9개 + action head 학습

조합 **1·6·16**의 기존 prefix9 실험과 반대 방향의 부분 동결 recipe입니다.
각 조합은 기존에 선택한 task당 1개 시연과 동일한 newterm PT100K 체크포인트를 사용합니다.
기존 FT 체크포인트에서 이어학습하지 않습니다.

| 모듈 | 이번 설정 |
|---|---|
| Expert L1–L9 | 동결 |
| Fullskill input / norm / projection / head | 동결 |
| Expert L10–L18 | 학습 |
| Action input / final norm / output head | 학습 |
| 공유 time / skill / goal projection | 동결 |
| Cond/VLM, bottleneck, visual bridge, auxiliary 및 termination 분기 | 기존 FT 방식으로 학습 |

`adaptation.freeze_skill_core: true`를 사용합니다. 현재 dual-bottleneck 모델에서는
앞쪽 visual bridge가 있어도 Expert L9를 추가로 풀지 않으며, 정확히 9+9로 나눕니다.
Fullskill head의 가중치는 고정하지만 기존 fullskill loss는 유지하므로 그 입력의
학습 가능한 Cond/bottleneck/bridge에는 gradient가 전달됩니다.

Batch16, LR2.5e-5, warmup500, 총10K 및 visual/termination/fullskill loss를 유지합니다.
Gradient checkpointing은 VLM·vision·action Expert·skill planner 모두 **true**입니다.
이번 실행은 5K·10K 체크포인트만 저장·보존합니다. 저장 간격 5K이며 3K는 저장하지 않습니다.
출력 suffix는 `expert_suffix9_id1`, `expert_suffix9_id6`, `expert_suffix9_id16`으로
기존 prefix9/freeze/unfreeze 출력과 구분됩니다.

아래는 설정 검사 명령입니다. GPU를 할당하거나 학습을 시작하지 않습니다.
저장소 최상위에서 실행합니다.

```bash
.venv/bin/python lerobot/skillVLA/libero/configs/train_skillVLA/FT/VSA/src/newtask_ft_vsa_config.py \
  --config lerobot/skillVLA/libero/configs/train_skillVLA/FT/recipes/newterm_action_suffix9/id1/vsa_ft_config.yaml
```

조합을 바꾸려면 `id1`을 `id6` 또는 `id16`으로 바꿉니다.
실제 학습 시에는 해당 YAML을 `NEWTASK_FT_VSA_CONFIG`에 지정하고 기존
`FT/VSA/submit_train.sh`를 사용합니다. 사용할 GPU/할당은 제출할 때 지정합니다.
학습 제출/실행 기록은 `.cache/maintenance/newterm_action_suffix9_L40S_20261204/`에 보관합니다.
