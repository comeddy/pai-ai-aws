# 실습 2-1: 장애물 인식 모델 Fine-tuning (SageMaker)

SageMaker Managed Training을 사용하여 사전학습된 객체 탐지 모델을 창고 환경에 맞게 Fine-tuning합니다.

---

## 사전 준비

- Stage 1에서 생성한 데이터셋이 S3에 업로드되어 있어야 합니다.
- SageMaker Studio 접속이 가능해야 합니다.

{% hint style="info" %}
데이터셋이 준비되지 않았다면 [Stage 1 Checkpoint](../data/checkpoint.md)를 참조하여 사전 제공 데이터셋을 복사하세요.
{% endhint %}

---

## Step 1: SageMaker Studio 접속

1. AWS 콘솔에서 **Amazon SageMaker** 서비스로 이동합니다.
2. 왼쪽 메뉴에서 **Studio**를 클릭합니다.
3. 도메인과 사용자 프로필을 선택하고 **Studio 열기**를 클릭합니다.

---

## Step 2: 노트북 열기

SageMaker Studio가 열리면 다음 노트북을 엽니다.

```
lab/training/perception_sagemaker.ipynb
```

{% hint style="info" %}
노트북이 보이지 않으면 좌측 파일 탐색기에서 프로젝트 루트 디렉터리를 확인하세요. Git 리포지토리를 Clone하지 않았다면 터미널을 열어 Clone합니다.
{% endhint %}

---

## Step 3: 데이터셋 확인 및 시각화

첫 번째 셀 그룹에서는 S3에 저장된 데이터셋을 확인하고 샘플을 시각화합니다.

```python
# 데이터셋 경로 확인
import sagemaker
session = sagemaker.Session()
bucket = session.default_bucket()
data_prefix = "workshop-data"

# 학습 데이터 목록 확인
!aws s3 ls s3://{bucket}/{data_prefix}/train/rgb/ --summarize | tail -3
```

노트북에서 RGB 이미지와 바운딩 박스 어노테이션을 함께 시각화하여 데이터 품질을 확인합니다. 각 객체 클래스(shelf, box, pallet, person, forklift)가 올바르게 라벨링되었는지 확인합니다.

---

## Step 4: SageMaker Estimator 설정

학습에 사용할 Estimator를 설정합니다. 노트북의 각 파라미터 의미를 이해합니다.

```python
from sagemaker.estimator import Estimator

estimator = Estimator(
    image_uri=training_image_uri,          # 학습 컨테이너 이미지
    role=role,                             # SageMaker 실행 역할
    instance_count=1,                      # 학습 인스턴스 수
    instance_type="ml.g5.2xlarge",         # GPU 인스턴스 타입
    output_path=f"s3://{bucket}/output",   # 모델 아티팩트 저장 경로
    sagemaker_session=session,
    hyperparameters={
        "epochs": 30,                      # 학습 에포크 수
        "batch-size": 16,                  # 배치 크기
        "learning-rate": 0.001,            # 학습률
        "backbone": "resnet50",            # 백본 네트워크
        "num-classes": 5,                  # 객체 클래스 수
        "pretrained": "true",              # 사전학습 가중치 사용
    },
)
```

| 파라미터 | 설명 |
|---------|------|
| `image_uri` | 학습 스크립트와 의존성이 포함된 Docker 컨테이너 이미지 |
| `instance_type` | GPU 가속을 위해 g5.2xlarge (NVIDIA A10G) 사용 |
| `backbone` | 사전학습된 ResNet-50을 특징 추출 백본으로 사용 |
| `pretrained` | ImageNet 가중치를 로드하여 Fine-tuning 시작점으로 활용 |

{% hint style="info" %}
**Transfer Learning vs Fine-tuning 차이**

- **Transfer Learning**: 사전학습된 백본을 고정(freeze)하고 새로운 헤드(head)만 학습합니다. 빠르지만 성능 상한이 있습니다.
- **Fine-tuning**: 백본의 일부 또는 전체 레이어도 함께 학습합니다. 더 높은 성능을 달성할 수 있지만 과적합 위험이 있습니다.

이 워크샵에서는 **Fine-tuning** 방식을 사용하여 백본의 후반부 레이어도 함께 학습합니다.
{% endhint %}

---

## Step 5: Training Job 시작 및 모니터링

```python
# 학습 시작
estimator.fit({
    "train": f"s3://{bucket}/{data_prefix}/train",
    "validation": f"s3://{bucket}/{data_prefix}/val",
})
```

학습이 시작되면 SageMaker가 자동으로 다음을 수행합니다.

1. GPU 인스턴스를 프로비저닝합니다.
2. 컨테이너 이미지를 다운로드합니다.
3. S3에서 데이터셋을 가져옵니다.
4. 학습 스크립트를 실행합니다.
5. 학습이 완료되면 모델 아티팩트를 S3에 저장하고 인스턴스를 종료합니다.

{% hint style="warning" %}
학습에 약 **15-30분**이 소요됩니다. 학습이 진행되는 동안 다음 섹션의 설명을 미리 읽어보는 것을 권장합니다.
{% endhint %}

---

## Step 6: CloudWatch에서 메트릭 확인

학습 중 메트릭을 실시간으로 확인할 수 있습니다.

1. AWS 콘솔에서 **CloudWatch** > **Logs** > **Log groups**로 이동합니다.
2. `/aws/sagemaker/TrainingJobs`를 검색합니다.
3. 현재 실행 중인 학습 Job의 로그 스트림을 클릭합니다.

또는 SageMaker Studio 노트북에서 직접 확인할 수 있습니다.

```python
from sagemaker.analytics import TrainingJobAnalytics

analytics = TrainingJobAnalytics(estimator.latest_training_job.name)
df = analytics.dataframe()
print(df.tail(10))
```

---

## Step 7: 학습 결과 해석

학습이 완료되면 다음 메트릭을 확인합니다.

### Loss Curve

- **Training Loss**: 학습 데이터에 대한 손실값. 에포크가 진행됨에 따라 지속적으로 감소해야 합니다.
- **Validation Loss**: 검증 데이터에 대한 손실값. Training Loss와 함께 감소하면 정상적인 학습입니다.

```
Loss
 │
 │\
 │ \  Training Loss
 │  \_____________________
 │   \
 │    \ Validation Loss
 │     \___________________
 │
 └─────────────────────────── Epoch
```

{% hint style="warning" %}
Validation Loss가 증가하기 시작하면 **과적합(overfitting)** 의 신호입니다. 이 경우 Early Stopping이 적용되어 최적의 체크포인트가 자동으로 선택됩니다.
{% endhint %}

### mAP (mean Average Precision)

- **mAP**는 객체 탐지 모델의 대표적인 성능 지표입니다.
- 각 클래스별 Average Precision(AP)의 평균값입니다.
- **mAP@0.5**: IoU 임계값 0.5에서의 정밀도. 이 워크샵에서는 **0.75 이상**을 목표로 합니다.
- **mAP@0.5:0.95**: 다양한 IoU 임계값에서의 평균. 보다 엄격한 평가 지표입니다.

---

## Step 8: 모델 테스트 및 시각화

학습된 모델로 테스트 셋에 대해 추론을 수행하고 결과를 시각화합니다.

```python
# 테스트 이미지에 대한 추론 결과 시각화
# 노트북의 해당 셀을 실행하면 바운딩 박스와 confidence score가 표시됩니다
```

시각화 결과에서 확인할 내용:

- 각 객체가 올바르게 탐지되었는지 (위치 정확도)
- 클래스 분류가 정확한지 (shelf, box, pallet 등)
- Confidence score가 적절한 수준인지 (일반적으로 0.5 이상)

---

## Step 9: Model Registry 등록

학습된 모델을 SageMaker Model Registry에 등록하여 버전을 관리합니다.

```python
from sagemaker.model import Model

model = Model(
    image_uri=inference_image_uri,
    model_data=estimator.model_data,
    role=role,
    sagemaker_session=session,
)

# Model Registry에 등록
model_package = model.register(
    model_package_group_name="pai-perception-model",
    content_types=["application/x-image"],
    response_types=["application/json"],
    inference_instances=["ml.g5.xlarge"],
    approval_status="PendingManualApproval",
)

print(f"모델 패키지 ARN: {model_package.model_package_arn}")
```

등록된 모델은 추후 배포 단계에서 사용됩니다.

---

## 다음 단계

Perception 모델 학습이 완료되었습니다. [실습 2-2: RL 기반 내비게이션 정책 학습](02-navigation-isaac-lab.md)으로 진행합니다.
