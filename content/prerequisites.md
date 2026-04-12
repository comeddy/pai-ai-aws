# 사전 준비 사항

워크샵을 원활하게 진행하기 위해 아래 사항들을 미리 준비해 주세요.

---

## 1. 필수 계정

### AWS 계정

- **관리자 권한**이 있는 AWS 계정이 필요합니다.
- IAM 사용자가 아닌 **루트 계정** 또는 `AdministratorAccess` 정책이 연결된 IAM 사용자를 사용하세요.
- 워크샵에서 사용하는 AWS 서비스:
  - Amazon EC2 (GPU 인스턴스)
  - Amazon SageMaker
  - Amazon S3
  - Amazon ECR
  - AWS IoT Greengrass
  - AWS IAM

> **주의**: AWS 계정이 없다면 [AWS 계정 생성](https://portal.aws.amazon.com/billing/signup) 페이지에서 새 계정을 만드세요. 새 계정은 프리 티어를 사용할 수 있지만, GPU 인스턴스는 프리 티어에 포함되지 않습니다.

### NVIDIA NGC 계정

- [NVIDIA NGC](https://ngc.nvidia.com/) 계정이 필요합니다.
- NGC에서 Isaac Sim, Isaac Lab 등의 컨테이너를 Pull하기 위해 **API Key**를 발급받아야 합니다.

**NGC API Key 발급 방법:**

1. [NGC 웹사이트](https://ngc.nvidia.com/)에 로그인합니다.
2. 우측 상단 프로필 아이콘 클릭 → **Setup** 선택
3. **Generate API Key** 클릭
4. 생성된 API Key를 안전한 곳에 저장합니다.

```bash
# NGC API Key 설정 (EC2 인스턴스에서 실행)
echo "export NGC_API_KEY=<your-api-key>" >> ~/.bashrc
source ~/.bashrc

# NGC 로그인 확인
docker login nvcr.io --username '$oauthtoken' --password $NGC_API_KEY
```

---

## 2. 필수 소프트웨어

로컬 머신(워크샵 참가자 PC)에 다음 소프트웨어를 설치하세요.

### AWS CLI v2

AWS 리소스를 CLI로 관리하기 위해 필요합니다.

**macOS:**
```bash
curl "https://awscli.amazonaws.com/AWSCLIV2.pkg" -o "AWSCLIV2.pkg"
sudo installer -pkg AWSCLIV2.pkg -target /
```

**Linux:**
```bash
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
unzip awscliv2.zip
sudo ./aws/install
```

**Windows:**
- [AWS CLI v2 MSI 설치 프로그램](https://awscli.amazonaws.com/AWSCLIV2.msi)을 다운로드하여 설치합니다.

**설치 확인 및 자격 증명 구성:**
```bash
# 버전 확인
aws --version
# 출력 예시: aws-cli/2.x.x Python/3.x.x ...

# AWS 자격 증명 구성
aws configure
# AWS Access Key ID: <your-access-key>
# AWS Secret Access Key: <your-secret-key>
# Default region name: us-east-1
# Default output format: json
```

### SSH 클라이언트

EC2 인스턴스에 접속하기 위해 필요합니다.

- **macOS/Linux**: 기본 내장 (터미널에서 `ssh` 명령어 사용)
- **Windows**: [PuTTY](https://www.putty.org/) 또는 Windows 10 이상의 기본 OpenSSH 클라이언트

```bash
# SSH 키 페어 생성 (아직 없는 경우)
ssh-keygen -t ed25519 -C "workshop-key"
```

### NICE DCV 클라이언트

Isaac Sim의 GUI를 사용하기 위해 원격 데스크톱 접속이 필요합니다.

- [NICE DCV 클라이언트 다운로드](https://download.nice-dcv.com/)
- 운영체제에 맞는 클라이언트를 설치하세요.
- NICE DCV는 GPU 가속 스트리밍을 지원하여 Isaac Sim을 원격에서 원활하게 사용할 수 있습니다.

---

## 3. 기본 지식

워크샵을 최대한 활용하기 위해 다음 분야의 기본 지식이 있으면 좋습니다.

| 분야 | 수준 | 설명 |
|------|------|------|
| **Python** | 필수 | 기본 문법, 패키지 관리 (pip), 스크립트 실행 |
| **Linux CLI** | 필수 | 파일 시스템 탐색, 명령어 실행, 환경 변수 설정 |
| **ML 기초** | 필수 | 모델 학습, 평가, 추론의 기본 개념. CNN, RL 기본 이해 |
| **Docker** | 권장 | 컨테이너 빌드, 실행, 이미지 관리 기본 |
| **ROS2** | 선택 | Sim2Real 단계에서 ROS2 노드, 토픽 개념이 필요. 워크샵 중 안내 제공 |

> **팁**: ML 기초가 부족하다면 [AWS Machine Learning University](https://aws.amazon.com/machine-learning/mlu/)에서 무료 강의를 수강할 수 있습니다.

---

## 4. GPU 인스턴스 할당량 확인

AWS 계정의 기본 GPU 인스턴스 할당량은 **0**일 수 있습니다. 워크샵 시작 전에 반드시 할당량을 확인하고 증가를 요청하세요.

### 필요한 인스턴스 할당량

| 인스턴스 타입 | 필요 vCPU 수 | 용도 |
|-------------|-------------|------|
| `g5.2xlarge` | 8 vCPU | 데이터 생성, RL 학습, Sim2Real |
| `g6e.4xlarge` | 16 vCPU | 시뮬레이션 검증 (고성능 렌더링) |
| `ml.g5.2xlarge` (SageMaker) | 8 vCPU | SageMaker Training Job |

### 할당량 확인 방법

**AWS CLI 사용:**
```bash
# EC2 G 및 VT 인스턴스 할당량 확인 (On-Demand)
aws service-quotas get-service-quota \
    --service-code ec2 \
    --quota-code L-DB2F2B96 \
    --region us-east-1 \
    --query 'Quota.Value'

# SageMaker Training ml.g5.2xlarge 할당량 확인
aws service-quotas get-service-quota \
    --service-code sagemaker \
    --quota-code L-A2D3E849 \
    --region us-east-1 \
    --query 'Quota.Value'
```

**AWS 콘솔 사용:**

1. [Service Quotas 콘솔](https://console.aws.amazon.com/servicequotas/)로 이동합니다.
2. **AWS 서비스** → **Amazon Elastic Compute Cloud (Amazon EC2)** 선택
3. `Running On-Demand G and VT instances` 검색
4. 현재 할당량이 **24 vCPU 이상**인지 확인합니다.

### 할당량 증가 요청 방법

```bash
# EC2 G/VT 인스턴스 할당량 증가 요청 (24 vCPU)
aws service-quotas request-service-quota-increase \
    --service-code ec2 \
    --quota-code L-DB2F2B96 \
    --desired-value 24 \
    --region us-east-1
```

또는 콘솔에서:

1. 해당 할당량 항목을 클릭합니다.
2. **할당량 증가 요청** 버튼을 클릭합니다.
3. 원하는 값(최소 24)을 입력하고 제출합니다.

> **주의**: 할당량 증가 요청은 승인까지 **1~3 영업일**이 소요될 수 있습니다. 워크샵 최소 1주일 전에 요청하세요.

---

## 5. 비용 안내

이 워크샵은 GPU 인스턴스를 사용하므로 비용이 발생합니다. 예상 비용을 확인하고, **워크샵 완료 후 반드시 리소스를 정리**하세요.

### 예상 시간당 비용 (US East - N. Virginia, 온디맨드 기준)

| 리소스 | 인스턴스 타입 | 예상 비용 (시간당) | 비고 |
|--------|-------------|-------------------|------|
| EC2 | g5.2xlarge | ~$1.2/hr | NVIDIA A10G GPU 1개 |
| EC2 | g6e.4xlarge | ~$2.4/hr | NVIDIA L40S GPU 1개 |
| SageMaker Training | ml.g5.2xlarge | ~$1.5/hr | 학습 시간에만 과금 |
| S3 | - | ~$0.023/GB/월 | 스토리지 비용 |
| ECR | - | ~$0.10/GB/월 | 컨테이너 이미지 저장 |
| NICE DCV | - | 무료 | EC2에 포함 |

### 워크샵 전체 예상 비용

| 시나리오 | 예상 소요 시간 | 예상 총 비용 |
|---------|-------------|-------------|
| 빠른 진행 (경험자) | ~4시간 | ~$15 - $20 |
| 일반 진행 | ~6-8시간 | ~$25 - $40 |
| 심화 탐구 포함 | ~10시간 이상 | ~$50+ |

### 비용 절약 팁

- **사용하지 않을 때는 인스턴스를 중지**하세요 (`Stop` — 종료가 아닌 중지).
  ```bash
  # EC2 인스턴스 중지
  aws ec2 stop-instances --instance-ids i-1234567890abcdef0
  ```
- **SageMaker Training Job**은 학습 완료 후 자동으로 인스턴스가 종료됩니다.
- **스팟 인스턴스**를 활용하면 최대 60-70% 할인을 받을 수 있습니다 (중단 가능성 있음).
- 워크샵 완료 후 반드시 [리소스 정리](cleanup/README.md) 가이드를 따라 모든 리소스를 삭제하세요.

> **경고**: GPU 인스턴스를 실행 상태로 방치하면 하루에 $30 이상의 비용이 발생할 수 있습니다. 워크샵 세션이 끝나면 반드시 인스턴스를 중지하거나 종료하세요.

---

## 6. 리전 선택

워크샵의 모든 리소스는 **동일한 리전**에 생성해야 합니다.

### 권장 리전

| 리전 | 코드 | 권장 이유 |
|------|------|----------|
| **US East (N. Virginia)** | `us-east-1` | GPU 인스턴스 가용성 높음, 대부분의 서비스 지원 |
| **US West (Oregon)** | `us-west-2` | GPU 인스턴스 가용성 높음, SageMaker 전체 기능 지원 |

### 리전 선택 시 고려사항

- **GPU 인스턴스 가용성**: `g5.2xlarge`와 `g6e.4xlarge` 인스턴스가 모두 사용 가능한 리전을 선택하세요.
- **서비스 가용성**: IoT Greengrass, SageMaker 등 워크샵에서 사용하는 모든 서비스가 지원되는 리전이어야 합니다.
- **지연 시간**: 참가자 위치에서 가까운 리전을 선택하면 NICE DCV 원격 데스크톱 응답성이 좋아집니다.

```bash
# 현재 설정된 리전 확인
aws configure get region

# 리전 변경 (필요한 경우)
aws configure set region us-east-1
```

> **참고**: 한국에서 접속하는 경우 `us-west-2`가 지연 시간 면에서 약간 유리할 수 있지만, `us-east-1`의 GPU 인스턴스 가용성이 더 높은 편입니다.

---

## 준비 완료 체크리스트

다음 항목을 모두 확인한 후 워크샵을 시작하세요.

- [ ] AWS 계정 준비 완료 (관리자 권한 확인)
- [ ] NVIDIA NGC 계정 생성 및 API Key 발급 완료
- [ ] AWS CLI v2 설치 및 자격 증명 구성 완료
- [ ] SSH 클라이언트 준비 완료
- [ ] NICE DCV 클라이언트 설치 완료
- [ ] GPU 인스턴스 할당량 확인 및 증가 요청 완료 (최소 24 vCPU)
- [ ] SageMaker Training 할당량 확인 완료
- [ ] 리전 선택 완료 (`us-east-1` 또는 `us-west-2`)

---

## 다음 단계

모든 준비가 완료되었다면 [환경 설정](setup/README.md)으로 이동하여 AWS 인프라를 구성하세요.
