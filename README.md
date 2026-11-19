# ETRI Robot Compression Evaluation

Pittsburgh30k 장소 인식(Visual Place Recognition) 모델에서 **관계 기반 지식 증류(KD)**와
**구조적 채널 축소**의 효과를 평가한 저장소입니다.
ResNet18 + NetVLAD64를 teacher로 사용하고, MobileNetV3-Large + NetVLAD64 student를
학습 가능 파라미터 기준 72%·76%·80% 압축 조건으로 비교했습니다.

학습, 실제 구조 축소, validation/test 평가와 80% KD-off 대조실험은 **2026-09-11**에 완료했습니다.
이 저장소에는 해당 실험의 실행 코드, 최종 결과, 재현 절차가 포함되어 있습니다.

## 최종 결과

학생 모델은 모두 **실제 구조 축소 후** 결과입니다. Checkpoint는 validation R@1로 선택했으며
test split은 모델 선택이나 조기 종료에 사용하지 않았습니다.

| 모델 | 선택 epoch | Test R@1 | R@5 | R@10 | R@20 |
|---|---:|---:|---:|---:|---:|
| ResNet18 teacher | 14 | 85.5927% | 91.9748% | 93.9554% | 95.3492% |
| V3 72% + KD | 46 | 81.8369% | 90.3756% | 92.8404% | 95.0411% |
| V3 76% + KD | 24 | 81.7488% | 90.3462% | 92.7377% | 94.9090% |
| V3 80% + KD | 32 | 81.8222% | 90.9184% | 93.0458% | 94.9677% |
| V3 80%, KD 없음 | 27 | 79.1960% | 89.2312% | 92.1215% | 94.2048% |

- 80% 압축 조건에서 KD로 Test R@1이 **+2.6262%p** 개선되었습니다.
- 대조군도 triplet 계수를 0.5로 유지해 `0.5 × Triplet + 0.5 × KD`와 `0.5 × Triplet`을 비교했습니다.
- V3 모델은 구조 축소 전후의 Recall@1/5/10/20이 validation/test 모두 동일했습니다.
- **80%는 teacher 대비 학습 가능 파라미터 감소율**입니다. 80% 모델의 실제 감소율은 trainable 80.0195%, total 13.1555%입니다.
- 80% reduced 모델은 total/trainable **2,445,152 / 426,080개**, checkpoint **9,967,823 bytes**입니다.

각 조건은 seed 42로 한 번씩 실행한 결과이며, 통계적 유의성·추론 속도·FLOPs·에너지는 측정하지 않았습니다.
파라미터 감소를 같은 비율의 실행 속도 개선으로 해석하지 않습니다.
압축률 상세와 보조 비교는 [최종 결과](docs/RESULTS.md)에 있습니다.

## 방법 요약

```text
Pittsburgh30k ─► ResNet18 + NetVLAD64 teacher 학습 (validation R@1로 epoch 선택)
              └► MobileNetV3-Large + NetVLAD64 student 학습
                   ├─ 마지막 InvertedResidual의 expansion 채널 L2-norm pruning (매 step zeroing)
                   ├─ 손실: 0.5 × Triplet + 0.5 × 관계 KD(teacher/student 검색 분포의 KL)
                   └─ validation R@1 최고 checkpoint → 0 채널 실제 제거(구조 축소) → test
```

- **관계 KD**: teacher와 student의 descriptor 차원이 달라도, 같은 query–후보 쌍의 cosine similarity를
  온도 0.1 softmax 분포로 만들어 `KL(teacher || student)`를 최소화합니다.
- **구조 축소**: expansion conv·BN, depthwise conv·BN, SE, projection 입력에 같은 채널 index를 적용해
  실제로 텐서 크기를 줄입니다. 블록 출력 160채널과 descriptor 크기(10,240)는 유지됩니다.

자세한 수식과 학습 설정은 [실험 방법](docs/METHOD.md)에 있습니다.

## 설치

기준 환경은 **Python 3.10, PyTorch 2.7.1+cu128, torchvision 0.22.1+cu128**입니다.
버전은 [requirements.txt](requirements.txt)에 고정되어 있으며, 명령은 저장소 루트에서 실행합니다.

```bash
git clone https://github.com/junsu0306/ETRI_Evaluation_Metric.git
cd ETRI_Evaluation_Metric
./scripts/bootstrap_env.sh
cp .env.example .env
```

`bootstrap_env.sh`는 `.venv`를 만들고 의존성과 이 패키지를 editable 모드로 설치합니다.
`.env`의 `CUDA_VISIBLE_DEVICES`로 사용할 GPU를 지정합니다. 데이터·run·cache 경로는
설정하지 않으면 저장소 루트 기준 기본값(`data/`, `artifacts/`)을 사용합니다.

## 빠른 확인 (데이터·GPU 불필요)

```bash
# 단위 테스트
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest

# 80% 조건 모델의 CPU forward·구조 축소·KD gradient 확인
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m robot_compression.cli smoke --cpu \
  --arch mobilenetv3-large --num-clusters 64 --pruning-ratio 0.49166666666666664

# 저장된 결과 파일의 체크섬과 수치 일관성 검증
.venv/bin/python scripts/verify_results.py
```

CPU 스레드를 제한하려면 앞에 `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`를 붙입니다.

## 전체 실험 재현

데이터 다운로드 → centroid 생성 → teacher 학습 → student 학습(KD-on/off) → 구조 축소 → test 순서이며,
모든 명령은 [재현 안내](docs/REPRODUCING.md)에 정리되어 있습니다.
CLI 진입점은 `python -m robot_compression.cli {check,smoke,cluster,train,reduce,test}`입니다.

## 저장소 구성

```text
src/robot_compression/   모델·데이터 로더·학습·pruning·CLI
scripts/                 환경 구성, 데이터 다운로드, 결과 검증
tests/                   KD gradient·구조 축소·checkpoint 선택 단위 테스트
docs/                    방법·결과·재현·코드 구조·데이터셋 문서
results/                 CSV/JSON 실험 결과와 출처 정보
```

| 문서 | 내용 |
|---|---|
| [실험 방법](docs/METHOD.md) | 모델, pruning 축, KD 목적함수, 학습·평가 조건 |
| [최종 결과](docs/RESULTS.md) | 전체 Recall, 압축률, 대조군, 해석 범위 |
| [재현 안내](docs/REPRODUCING.md) | 설치부터 평가까지의 명령 |
| [코드 구조](docs/ARCHITECTURE.md) | 모듈별 역할, 실행 흐름, 테스트 범위 |
| [데이터셋](docs/DATASET.md) | 다운로드, split, 디렉터리 구성 |
| [결과 파일 설명](results/README.md) | `results/` 각 파일과 열의 의미 |

## 제공 범위

Git에는 코드·테스트·문서와 작은 CSV/JSON 결과만 포함합니다.
데이터셋, ImageNet 가중치, 학습 checkpoint, centroid, cache, 로그는 포함하지 않습니다.
저장된 결과의 무결성은 `verify_results.py`로 바로 확인할 수 있지만,
**동일 checkpoint의 재평가에는 별도로 보관된 가중치가 필요**합니다(SHA-256은 `results/provenance.json`에 기록).
새로 학습하면 환경과 난수 실행 차이로 수치가 달라질 수 있습니다.
