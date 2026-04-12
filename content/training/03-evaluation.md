# 실습 2-3: 모델 평가 및 아티팩트 관리

학습된 Perception 모델과 Navigation 정책을 체계적으로 평가하고, 모델 아티팩트를 관리합니다.

---

## Perception 모델 평가

### mAP (mean Average Precision) 이해

mAP는 객체 탐지 모델의 표준 성능 지표입니다.

| 지표 | 의미 | 이 워크샵 목표 |
|------|------|---------------|
| **Precision** | 탐지한 것 중 실제 객체인 비율 | - |
| **Recall** | 실제 객체 중 탐지한 비율 | - |
| **AP** | Precision-Recall 곡선 아래 면적 (클래스별) | - |
| **mAP@0.5** | IoU 0.5 기준 전체 클래스 AP 평균 | 0.75 이상 |
| **mAP@0.5:0.95** | IoU 0.5~0.95 구간 평균 | 0.50 이상 |

{% hint style="info" %}
**IoU (Intersection over Union)** 는 예측 바운딩 박스와 정답 바운딩 박스의 겹침 정도를 나타냅니다. IoU가 0.5 이상이면 올바른 탐지로 간주합니다.
{% endhint %}

### 테스트 셋 추론 결과 시각화

SageMaker 노트북에서 테스트 셋에 대한 추론을 수행합니다.

```python
# 테스트 셋 추론
from utils.evaluation import evaluate_perception

results = evaluate_perception(
    model_path=estimator.model_data,
    test_data=f"s3://{bucket}/{data_prefix}/test",
)

# 전체 mAP 출력
print(f"mAP@0.5: {results['mAP_50']:.4f}")
print(f"mAP@0.5:0.95: {results['mAP_50_95']:.4f}")
```

시각화 셀을 실행하면 테스트 이미지에 예측 바운딩 박스(파란색)와 정답 바운딩 박스(초록색)가 함께 표시됩니다.

### 클래스별 AP 분석

각 객체 클래스의 탐지 성능을 개별적으로 확인합니다.

```python
# 클래스별 AP 출력
for cls_name, ap in results["per_class_ap"].items():
    print(f"  {cls_name:12s}: AP = {ap:.4f}")
```

예상 결과:

| 클래스 | AP@0.5 | 비고 |
|--------|--------|------|
| shelf | 0.85+ | 크고 정적인 객체로 탐지가 용이 |
| box | 0.80+ | 크기와 형태가 다양하여 약간의 편차 발생 |
| pallet | 0.82+ | 규격화된 형태로 비교적 안정적 |
| person | 0.70+ | 다양한 자세와 의상으로 인해 난이도 높음 |
| forklift | 0.78+ | 다양한 각도에서의 형태 변화 존재 |

{% hint style="warning" %}
특정 클래스의 AP가 현저히 낮다면, 해당 클래스의 학습 데이터 양이 부족하거나 데이터 분포가 편향되었을 가능성이 있습니다. Stage 1의 Replicator 설정에서 해당 객체의 출현 빈도를 확인해보세요.
{% endhint %}

---

## Navigation 정책 평가

### Isaac Lab 평가 모드 실행

학습된 정책을 평가 모드로 실행합니다. 평가 모드에서는 정책이 확률적(stochastic)이 아닌 결정적(deterministic)으로 동작합니다.

```bash
python lab/training/navigation_train.py \
  --num-envs 64 \
  --checkpoint output/training/logs/best_policy.pt \
  --eval-only \
  --eval-episodes 200
```

### 평가 지표

| 지표 | 설명 | 목표 |
|------|------|------|
| **성공률 (Success Rate)** | 목표 지점에 도달한 에피소드 비율 | 80% 이상 |
| **충돌률 (Collision Rate)** | 장애물과 충돌한 에피소드 비율 | 10% 이하 |
| **평균 에피소드 길이** | 목표 도달까지 평균 타임스텝 수 | 짧을수록 좋음 |
| **평균 경로 효율** | 실제 경로 / 최단 경로 비율 | 1.0에 가까울수록 좋음 |

```python
# 평가 결과 출력 예시
Evaluation Results (200 episodes):
  Success Rate:        84.5%
  Collision Rate:       7.0%
  Avg Episode Length:  156.3 steps
  Avg Path Efficiency:  1.28
```

### 다양한 시나리오에서의 정책 행동 관찰

평가 모드에서 다양한 시나리오의 정책 행동을 관찰합니다.

| 시나리오 | 관찰 포인트 |
|---------|------------|
| 열린 공간 | 직선으로 빠르게 목표에 접근하는지 |
| 좁은 통로 | 속도를 줄이고 벽과 거리를 유지하며 통과하는지 |
| 장애물 밀집 구간 | 장애물 사이를 안전하게 회피하며 진행하는지 |
| 막다른 길 | 후진하거나 방향을 전환하여 우회 경로를 찾는지 |

---

## 모델 아티팩트 S3 저장

학습된 모델을 다음 단계(시뮬레이션 테스트, 실제 배포)에서 사용할 수 있도록 S3에 저장합니다.

### Perception 모델: ONNX 포맷

ONNX(Open Neural Network Exchange) 포맷으로 변환하면 다양한 런타임(TensorRT, ONNX Runtime 등)에서 추론할 수 있습니다.

```bash
# ONNX 변환은 노트북에서 수행 후, 로컬에 저장된 파일을 S3에 업로드
aws s3 cp output/models/perception_model.onnx \
  s3://$PAI_S3_BUCKET/models/perception/v1/perception_model.onnx
```

### Navigation 정책: PyTorch checkpoint + ONNX

Navigation 정책은 PyTorch checkpoint와 ONNX 두 가지 포맷으로 저장합니다.

```bash
# PyTorch checkpoint (추가 학습에 사용)
aws s3 cp output/training/logs/best_policy.pt \
  s3://$PAI_S3_BUCKET/models/navigation/v1/navigation_policy.pt

# ONNX 포맷 (추론/배포에 사용)
aws s3 cp output/models/navigation_policy.onnx \
  s3://$PAI_S3_BUCKET/models/navigation/v1/navigation_policy.onnx
```

### 저장된 아티팩트 확인

```bash
aws s3 ls s3://$PAI_S3_BUCKET/models/ --recursive
```

예상 출력:

```
2026-04-12 12:30:00   45678901  models/perception/v1/perception_model.onnx
2026-04-12 12:35:00   12345678  models/navigation/v1/navigation_policy.pt
2026-04-12 12:35:00    8901234  models/navigation/v1/navigation_policy.onnx
```

---

## SageMaker Model Registry 관리

### 모델 버전 관리의 중요성

모델을 반복적으로 개선할 때, 각 버전의 성능 지표와 설정을 체계적으로 추적하는 것이 중요합니다.

| 관리 항목 | 설명 |
|-----------|------|
| **모델 버전** | 학습 날짜, 하이퍼파라미터, 데이터셋 버전 추적 |
| **성능 지표** | mAP, 성공률 등 핵심 메트릭 기록 |
| **승인 상태** | PendingManualApproval → Approved 워크플로 |
| **아티팩트 위치** | S3 경로와 모델 포맷 정보 |

### 등록 확인 방법

SageMaker 콘솔 또는 SDK를 사용하여 등록된 모델을 확인합니다.

```python
import boto3

sm_client = boto3.client("sagemaker")

# 모델 패키지 그룹의 모든 버전 조회
response = sm_client.list_model_packages(
    ModelPackageGroupName="pai-perception-model",
    SortBy="CreationTime",
    SortOrder="Descending",
)

for pkg in response["ModelPackageSummaryList"]:
    print(f"Version: {pkg['ModelPackageVersion']}")
    print(f"  Status: {pkg['ModelApprovalStatus']}")
    print(f"  Created: {pkg['CreationTime']}")
    print()
```

AWS 콘솔에서 확인하려면:

1. **SageMaker** > **Models** > **Model Registry**로 이동합니다.
2. `pai-perception-model` 그룹을 클릭합니다.
3. 등록된 모델 버전 목록과 각 버전의 상세 정보를 확인할 수 있습니다.

---

## 다음 단계

두 모델의 학습과 평가, 아티팩트 관리가 완료되었습니다. [Stage 3: Simulation](../simulation/README.md)에서 학습된 모델을 시뮬레이션 환경에서 통합 테스트합니다.
