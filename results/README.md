# 결과 파일 설명

2026-09-11에 완료한 실험의 측정값을 CSV/JSON으로 정리한 디렉터리다.
Recall 값은 모두 **0–1 범위**다(문서의 표는 %로 표기).
모든 파일은 `scripts/verify_results.py`로 체크섬과 상호 일관성을 검사할 수 있다.

```bash
.venv/bin/python scripts/verify_results.py
```

## 모델 ID

| ID | 설명 |
|---|---|
| `teacher_epoch14_official` | 최종 teacher. ResNet18 + NetVLAD64, epoch 14 선택 |
| `teacher_original_4ep` | 초기 teacher(4 epoch). V2 보조 실험의 teacher |
| `v2_kdon`, `v2_kdoff` | MobileNetV2 student 보조 실험 (KD-on / KD-off, KD-off의 triplet 계수는 1) |
| `v3_c72_kdon_teacher14` | MobileNetV3-Large, 목표 72% 압축, KD-on |
| `v3_c76_kdon_teacher14` | MobileNetV3-Large, 목표 76% 압축, KD-on |
| `v3_c80_kdon_teacher14` | MobileNetV3-Large, 목표 80% 압축, KD-on |
| `v3_c80_kdoff` | MobileNetV3-Large, 목표 80% 압축, KD-off 대조군 (`0.5 × Triplet`) |

모델 형태(`form`)는 다음 세 가지다.

- `unpruned`: pruning을 적용하지 않은 모델 (teacher).
- `zero_pruned`: 선택된 채널이 0으로 고정된 학습 원본. 텐서 크기는 그대로다.
- `reduced`: 0인 채널을 실제로 제거한 추론용 모델.

## 파일

### `final_comparison.csv`

모델·형태별 14행. 최종 비교의 기준 표다.

| 열 | 의미 |
|---|---|
| `model`, `form` | 모델 ID와 형태 |
| `epoch` | validation R@1로 선택된 epoch |
| `checkpoint` | 원본 checkpoint의 저장소 기준 상대 경로. 가중치는 Git에 포함되지 않는다 |
| `sha256`, `bytes` | checkpoint 파일의 SHA-256과 크기 |
| `total`, `trainable` | 전체 / 학습 가능 파라미터 수 |
| `val_r1` … `val_r20` | validation Recall@1/5/10/20 |
| `test_r1` … `test_r20` | test Recall@1/5/10/20 |

### `kd_ablation.csv`

80% 조건의 KD-on/off를 zero-pruned·reduced 형태로 비교한 4행.
`condition`(`on`/`off`) 외의 열은 `final_comparison.csv`의 해당 행과 같다.

### `epochs/<model>.csv`

각 모델의 전체 epoch 기록이다.

| 열 | 의미 |
|---|---|
| `epoch` | 1부터 시작하는 epoch 번호 |
| `loss` | 가중합 손실의 epoch 평균 (KD-on: `0.5 × triplet + 0.5 × kd`) |
| `triplet_loss`, `kd_loss` | 가중치를 곱하기 전 각 손실의 epoch 평균 |
| `learning_rate` | 해당 epoch의 학습률 |
| `recall_at_1` … `recall_at_20` | 해당 epoch 종료 후 validation Recall |
| `best_r1`, `best_r5` | 해당 epoch까지의 최고 validation R@1, R@5 |
| `is_best_r1`, `is_best_r5` | 해당 epoch에서 최고 기록을 갱신했는지 (1/0) |
| `total_parameters`, `trainable_parameters`, `zero_parameters` | 학습 중 모델의 파라미터 수와 0인 파라미터 수 |

### `configs/<model>.json`

학습에 사용한 인자다. 로컬 출력 경로처럼 실행 환경에만 해당하는 값은 제외했다.
`kd_weight`, `triplet_weight`, `pruning_ratio`(expansion 채널 제거 비율), `teacher_model`이 조건을 구분하는 핵심 값이다.
KD-off 대조군에는 `kd_objective`와 `teacher_usage`가 추가로 기록되어 있다.

### `evaluations/<model>_<form>_<split>.json`

`cli test` 출력이다. `checkpoint`, 선택 epoch(`checkpoint_epoch`), `split`, `recalls`(`recall@1/5/10/20`),
`parameter_report`(`total`, `trainable`, `nonzero`, `zero`)를 담고 있다.
절대 경로 접두사만 제거했고 수치는 원본과 같다.
Teacher와 zero-pruned 모델의 validation 값은 별도 JSON이 없고 `epochs/`의 선택 epoch 기록을 사용한다.

### `provenance.json`

결과의 출처 정보다.

- `models`: 모델별 원본 run 이름, 원본 설정·지표 파일의 SHA-256, seed, 완료/선택 epoch, 종료 사유(`stop_reason`),
  형태별 checkpoint SHA-256·크기와 평가 JSON의 원본 ↔ 저장소 파일 대응.
- `export_sha256`: 이 디렉터리에 있는 CSV/JSON 38개의 SHA-256. `verify_results.py`가 검사한다.
- `dataset`, `training_environment`, `centroids`: split 크기, 실행 환경 버전, NetVLAD centroid 파일 SHA-256.
- `notes`: 결과 해석과 정리 과정에 대한 메모.
