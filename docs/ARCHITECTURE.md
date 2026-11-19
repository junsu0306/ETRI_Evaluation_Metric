# 코드 구조

## 모듈

| 파일 | 역할 |
|---|---|
| `src/robot_compression/cli.py` | `check`, `smoke`, `cluster`, `train`, `reduce`, `test` 하위 명령. checkpoint·`metrics.csv`·run metadata 기록 |
| `config.py` | `.env` 로드와 저장소 기준 데이터/run/cache/centroid 경로 |
| `models/factory.py` | 백본(ResNet18, MobileNetV2, MobileNetV3) 구성, 학습 가능 블록 지정, NetVLAD 연결, centroid 로드 |
| `models/netvlad.py` | soft assignment, residual aggregation, intra/L2 normalization |
| `data/pittsburgh.py` | `.mat` split 로드, 전처리, positive/negative 후보 선택과 triplet 구성 |
| `training/engine.py` | descriptor 추출, Recall@N 평가, centroid 생성, 관계 KD 손실, feature cache, epoch 학습 |
| `compression/mobilenet.py` | 파라미터 집계, V2/V3 zero pruning, 연결된 축을 함께 줄이는 구조 축소 |
| `kd_control.py` | 최종 80% KD-off 대조군의 `0.5 × Triplet` 학습 진입점 |

| 스크립트 | 역할 |
|---|---|
| `scripts/bootstrap_env.sh` | Python 3.10 `.venv` 생성, `requirements.txt`와 패키지 설치 |
| `scripts/download_pittsburgh.sh` | Pittsburgh 아카이브 다운로드, MD5 검사, 압축 해제 |
| `scripts/verify_results.py` | `results/`의 체크섬, epoch 선택, 평가 JSON과 비교표의 일관성 검증 |

## 실행 흐름

```text
check ─► cluster (backbone별 centroid) ─► train teacher ─► train student ─► reduce ─► test
                                                       (KD-on: cli / KD-off: kd_control)
```

1. `check`는 데이터 디렉터리와 `.mat` 명세를 검사하고 validation DB/query 수를 출력한다.
2. `cluster`는 train 이미지에서 descriptor를 샘플링해 NetVLAD centroid(`.hdf5`)를 만든다.
3. `train`은 매 epoch 후 validation Recall@1/5/10/20을 계산해 `metrics.csv`에 기록하고,
   R@1 최고 모델을 `checkpoints/best_r1.pt`로 저장한다. R@1이 `--patience` epoch 동안 개선되지 않으면 종료한다.
4. `--pruning`이 있으면 학습 시작 시 채널을 선택하고 매 optimizer step 후 해당 채널을 다시 0으로 만든다.
5. `reduce`는 0인 채널을 실제로 제거한 추론용 checkpoint를 만든다.
6. `test`는 지정 split 전체 DB 검색으로 Recall@N과 파라미터 수를 JSON으로 저장한다.

상세 명령은 [재현 안내](REPRODUCING.md)에 있다.

## 설계 요점

- **관계 KD**: teacher와 student는 descriptor 차원이 달라도(16,384 vs 10,240) 같은 query–후보 쌍의
  검색 분포로 KD를 계산한다. Teacher는 고정되어 `no_grad`로 계산하고 student만 gradient를 받는다.
  KD-on 학습은 teacher의 train descriptor를 cache해 재사용한다.
- **고정 백본**: student는 마지막 InvertedResidual과 NetVLAD만 학습한다. 앞쪽 parameter는 고정하고
  BatchNorm 통계가 바뀌지 않도록 해당 구간을 eval 모드로 유지한다.
- **V3 구조 축소**: 마지막 블록 내부 expansion 채널과 연결된 BN/depthwise/SE/projection 입력을 함께 줄이며
  블록 출력은 160채널로 유지한다. V2(보조 실험)는 마지막 projection 출력 채널과 NetVLAD assignment/centroid
  차원까지 줄인다.
- **Checkpoint**: 구조 metadata와 `state_dict`를 저장한다. 구조가 축소된 checkpoint는 optimizer/scheduler가
  제거된 추론용이며 학습 재개에 사용할 수 없다.
- **ImageNet 가중치**: 기록된 결과와 맞추기 위해 torchvision `IMAGENET1K_V1` 가중치를 명시적으로 사용한다.

## 테스트

`pytest`는 데이터셋과 GPU 없이 CPU에서 실행된다.

| 파일 | 검증 내용 |
|---|---|
| `tests/test_smoke.py` | NetVLAD 정규화, KD gradient가 student에 전달되는지, 서로 다른 descriptor 차원의 관계 KD, 72/76/80% 목표의 채널 수와 파라미터 수, pruning·축소 후 forward, 고정 BatchNorm, teacher cache index 순서 |
| `tests/test_training.py` | R@1 기준 checkpoint 선택과 patience 경계에서의 조기 종료, V3 구조 축소 전후 descriptor 동일성 |
| `tests/test_kd_control.py` | KD-off 대조군의 `0.5 × Triplet` gradient와 로그, 잘못된 설정·재개 거부, teacher 추론 생략 |
