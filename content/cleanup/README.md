# 리캡 및 리소스 정리

워크샵을 완료하신 것을 축하합니다! 이 섹션에서는 전체 파이프라인을 복습하고, AWS 리소스를 안전하게 정리하는 방법을 안내합니다.

---

## 전체 파이프라인 리캡

이 워크샵에서 우리는 **Physical AI 로봇 개발의 전체 라이프사이클**을 경험했습니다.

### Stage 1: Data — 합성 데이터 생성

- **NVIDIA Isaac Sim**과 **Cosmos**를 활용하여 창고 환경의 합성 데이터를 생성
- 다양한 조명, 텍스처, 오브젝트 배치를 통한 도메인 랜덤화 적용
- 생성된 데이터셋을 **Amazon S3**에 체계적으로 저장

### Stage 2: Training — 모델 학습

- **Amazon SageMaker**에서 Perception 모델 fine-tuning 수행
- **Isaac Lab** 환경에서 Navigation RL(강화학습) 에이전트 학습
- 학습된 모델 아티팩트를 S3에 저장

### Stage 3: Simulation — 시뮬레이션 검증

- **g6e.4xlarge** GPU 인스턴스에서 OmniGraph 파이프라인 통합
- Perception + Navigation 모델을 결합한 End-to-End 시뮬레이션
- 다양한 시나리오(장애물, 동적 환경 등)에서 성능 검증

### Stage 4: Sim2Real — 실제 배포

- **TensorRT**를 활용한 모델 최적화 (추론 속도 향상)
- **Isaac ROS** 패키지로 로봇 소프트웨어 패키징
- **Amazon ECR** 컨테이너 레지스트리에 이미지 푸시
- **AWS IoT Greengrass**를 통한 엣지 디바이스 배포

---

## 전체 데이터 흐름

```mermaid
graph LR
    A[합성 데이터 생성<br/>Isaac Sim + Cosmos] --> B[Amazon S3<br/>데이터 저장소]
    B --> C[모델 학습<br/>SageMaker + Isaac Lab]
    C --> D[Amazon S3<br/>모델 아티팩트]
    D --> E[시뮬레이션 검증<br/>g6e.4xlarge]
    E --> F[TensorRT 최적화]
    F --> G[Amazon ECR<br/>컨테이너 이미지]
    G --> H[AWS IoT Greengrass<br/>엣지 배포]
    H --> I[엣지 로봇<br/>실제 운영]

    style A fill:#76b900,color:#fff
    style C fill:#76b900,color:#fff
    style E fill:#76b900,color:#fff
    style F fill:#76b900,color:#fff
    style B fill:#ff9900,color:#fff
    style D fill:#ff9900,color:#fff
    style G fill:#ff9900,color:#fff
    style H fill:#ff9900,color:#fff
    style I fill:#232f3e,color:#fff
```

**텍스트 요약:**

```
합성 데이터 → S3 → 모델 학습 → S3 → 시뮬레이션 검증 → TensorRT → ECR → Greengrass → 엣지 로봇
```

---

## 리소스 정리

{% hint style="danger" %}
**리소스를 정리하지 않으면 계속 비용이 발생합니다!** 워크샵이 끝나면 반드시 아래 절차에 따라 모든 AWS 리소스를 정리해 주세요.
{% endhint %}

### 자동 정리 스크립트 실행

워크샵에서 사용한 리소스를 한 번에 정리하려면 아래 스크립트를 실행하세요:

```bash
cd ~/pai-ai-aws
bash scripts/cleanup.sh
```

{% hint style="info" %}
스크립트 실행 전에 AWS CLI 자격 증명이 올바르게 설정되어 있는지 확인하세요.
{% endhint %}

### 수동 확인 체크리스트

스크립트 실행 후에도 아래 항목들을 **수동으로 확인**하여 모든 리소스가 정리되었는지 점검하세요:

- [ ] **EC2 인스턴스** 종료 확인
  - AWS Console > EC2 > Instances 에서 실행 중인 인스턴스가 없는지 확인
  - 특히 `g6e.4xlarge` 등 GPU 인스턴스 확인 (시간당 비용이 높음)

- [ ] **SageMaker 도메인/엔드포인트** 삭제 확인
  - AWS Console > SageMaker > Domains 확인
  - AWS Console > SageMaker > Inference > Endpoints 확인
  - 노트북 인스턴스가 중지/삭제되었는지 확인

- [ ] **S3 버킷** 비우기/삭제 확인
  - 워크샵에서 생성한 버킷 목록 확인
  - 버킷 내 모든 객체 삭제 후 버킷 삭제

- [ ] **CloudFormation 스택** 삭제 확인
  - AWS Console > CloudFormation > Stacks 에서 워크샵 관련 스택 확인
  - DELETE_FAILED 상태의 스택이 있다면 수동 리소스 정리 후 재시도

- [ ] **ECR 레포지토리** 삭제 확인
  - AWS Console > ECR > Repositories 에서 워크샵 관련 레포지토리 확인
  - 이미지가 포함된 레포지토리는 `--force` 옵션으로 삭제

- [ ] **IoT Greengrass 리소스** 정리 확인
  - AWS Console > IoT Greengrass > Core devices 확인
  - 배포(Deployment) 및 컴포넌트 삭제 확인
  - IoT Thing, 인증서, 정책 삭제 확인

### AWS CLI로 확인하기

터미널에서 아래 명령어로 남아 있는 리소스를 빠르게 확인할 수 있습니다:

```bash
# EC2 인스턴스 확인
aws ec2 describe-instances --filters "Name=instance-state-name,Values=running" \
  --query 'Reservations[].Instances[].[InstanceId,InstanceType,Tags[?Key==`Name`].Value|[0]]' \
  --output table

# SageMaker 엔드포인트 확인
aws sagemaker list-endpoints --output table

# S3 버킷 확인
aws s3 ls

# CloudFormation 스택 확인
aws cloudformation list-stacks --stack-status-filter CREATE_COMPLETE UPDATE_COMPLETE \
  --query 'StackSummaries[].[StackName,StackStatus]' --output table

# ECR 레포지토리 확인
aws ecr describe-repositories --query 'repositories[].[repositoryName]' --output table

# IoT Greengrass 코어 디바이스 확인
aws greengrassv2 list-core-devices --output table
```

{% hint style="warning" %}
일부 리소스는 삭제에 시간이 걸릴 수 있습니다. 몇 분 후에 다시 확인하여 모든 리소스가 완전히 삭제되었는지 점검하세요.
{% endhint %}

---

## 비용 발생 주의 사항

| 리소스 | 예상 시간당 비용 | 비고 |
|--------|-----------------|------|
| g6e.4xlarge EC2 | ~$1.53/hr | GPU 인스턴스 |
| SageMaker 엔드포인트 | 인스턴스 유형별 상이 | 24시간 실행 시 높은 비용 |
| S3 저장소 | ~$0.023/GB/월 | 대용량 데이터셋 주의 |
| NAT Gateway | ~$0.045/hr | VPC 내 존재 시 지속 과금 |

{% hint style="danger" %}
특히 **GPU 인스턴스**와 **SageMaker 엔드포인트**는 시간당 비용이 높으므로, 워크샵 종료 후 즉시 정리하는 것을 강력히 권장합니다!
{% endhint %}
