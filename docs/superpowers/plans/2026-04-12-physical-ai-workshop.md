# Physical AI on AWS Workshop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** GitBook 기반 셀프페이스 워크샵을 구축하여 입문 엔지니어가 NVIDIA+AWS 스택으로 AMR 자율주행 파이프라인(Data→Training→Simulation→Sim2Real)을 체험할 수 있게 한다.

**Architecture:** GitBook 정적 사이트 + CloudFormation 인프라 코드 + Python/Shell 실습 스크립트. 콘텐츠는 한국어, 코드 주석은 영어. 각 Stage는 독립 디렉토리로 구성하며 checkpoint 데이터로 단계 건너뛰기를 지원한다.

**Tech Stack:** GitBook (Markdown + SUMMARY.md), AWS CloudFormation, Python 3.10+, NVIDIA Isaac Sim/Lab/Cosmos, AWS SageMaker/S3/ECR/IoT Greengrass

---

## File Structure

```
pai-ai-aws/
├── book.json                              # GitBook 설정
├── SUMMARY.md                             # GitBook 목차 (좌측 네비게이션)
├── README.md                              # Home: 워크샵 소개
│
├── content/
│   ├── prerequisites.md                   # 사전 준비 사항
│   ├── architecture.md                    # 아키텍처 개요도
│   │
│   ├── setup/                             # Stage 0: 환경 설정
│   │   ├── README.md                      # Stage 0 개요
│   │   ├── 01-aws-account.md              # 0-1. AWS 계정/네트워크
│   │   ├── 02-ec2-gpu.md                  # 0-2. EC2 GPU 인스턴스
│   │   ├── 03-ngc-container.md            # 0-3. NGC 컨테이너
│   │   └── 04-sagemaker.md                # 0-4. SageMaker 도메인
│   │
│   ├── data/                              # Stage 1: Data
│   │   ├── README.md                      # Stage 1 개요 + 학습 포인트
│   │   ├── 01-isaac-sim-warehouse.md      # 1-1. 창고 환경 구성
│   │   ├── 02-cosmos-scenario.md          # 1-2. Cosmos 시나리오 다양화
│   │   ├── 03-replicator-data.md          # 1-3. Replicator 데이터 수집
│   │   ├── 04-preprocessing-s3.md         # 1-4. 전처리 및 S3 업로드
│   │   └── checkpoint.md                  # Checkpoint 안내
│   │
│   ├── training/                          # Stage 2: Model Training
│   │   ├── README.md                      # Stage 2 개요 + 학습 포인트
│   │   ├── 01-perception-sagemaker.md     # 2-1. Perception fine-tuning
│   │   ├── 02-navigation-isaac-lab.md     # 2-2. RL 내비게이션 정책
│   │   ├── 03-evaluation.md               # 2-3. 평가 및 아티팩트 관리
│   │   └── checkpoint.md                  # Checkpoint 안내
│   │
│   ├── simulation/                        # Stage 3: Simulation
│   │   ├── README.md                      # Stage 3 개요 + 학습 포인트
│   │   ├── 01-model-integration.md        # 3-1. 모델 통합
│   │   ├── 02-scenario-testing.md         # 3-2. 시나리오 테스트
│   │   ├── 03-benchmark.md                # 3-3. 벤치마크/실패 분석
│   │   └── checkpoint.md                  # Checkpoint 안내
│   │
│   ├── sim2real/                          # Stage 4: Sim2Real
│   │   ├── README.md                      # Stage 4 개요 + 학습 포인트
│   │   ├── 01-tensorrt-optimization.md    # 4-1. TensorRT 최적화
│   │   ├── 02-isaac-ros-package.md        # 4-2. Isaac ROS 패키지
│   │   ├── 03-greengrass-deploy.md        # 4-3. Greengrass 배포
│   │   └── 04-domain-adaptation.md        # 4-4. (선택) 도메인 적응
│   │
│   └── cleanup/                           # 마무리
│       ├── README.md                      # 리캡 + 정리
│       └── next-steps.md                  # 다음 단계/참고 자료
│
├── infra/
│   ├── cfn-workshop-base.yaml             # CloudFormation: VPC, IAM, S3
│   ├── cfn-ec2-gpu.yaml                   # CloudFormation: EC2 GPU 인스턴스
│   └── cfn-sagemaker.yaml                 # CloudFormation: SageMaker 도메인
│
├── scripts/
│   ├── verify_setup.sh                    # 환경 검증 스크립트
│   └── cleanup.sh                         # 리소스 정리 스크립트
│
├── lab/
│   ├── data/
│   │   ├── warehouse_scene.py             # Isaac Sim 창고 환경 구성
│   │   ├── cosmos_generate.py             # Cosmos 시나리오 생성
│   │   ├── replicator_collect.py          # Replicator 데이터 수집
│   │   └── preprocess_upload.py           # 전처리 및 S3 업로드
│   │
│   ├── training/
│   │   ├── perception_train.py            # SageMaker 학습 스크립트
│   │   ├── perception_sagemaker.ipynb     # SageMaker 노트북
│   │   ├── navigation_env.py              # Isaac Lab RL 환경 정의
│   │   └── navigation_train.py            # PPO 학습 스크립트
│   │
│   ├── simulation/
│   │   ├── integrate_models.py            # OmniGraph 파이프라인 구성
│   │   ├── run_scenarios.py               # 시나리오 배치 실행
│   │   └── benchmark_report.py            # 벤치마크 리포트 생성
│   │
│   └── sim2real/
│       ├── convert_tensorrt.py            # TensorRT 변환
│       ├── Dockerfile.isaac-ros           # Isaac ROS 컨테이너
│       ├── greengrass_component.json      # Greengrass 컴포넌트 정의
│       └── deploy_greengrass.py           # Greengrass 배포 스크립트
│
└── static/
    └── images/                            # 아키텍처 다이어그램 등
```

---

## Task 1: GitBook 프로젝트 스캐폴딩

**Files:**
- Create: `book.json`
- Create: `SUMMARY.md`
- Create: `README.md`
- Create: `.gitignore`

- [ ] **Step 1: git 저장소 초기화**

```bash
cd /home/ec2-user/pai-ai-aws
git init
```

- [ ] **Step 2: .gitignore 생성**

```gitignore
# GitBook
_book/
node_modules/

# Python
__pycache__/
*.pyc
.venv/
*.egg-info/

# OS
.DS_Store
Thumbs.db

# IDE
.vscode/
.idea/

# AWS
.aws/
```

- [ ] **Step 3: book.json 생성**

```json
{
  "title": "Physical AI on AWS Workshop",
  "description": "NVIDIA + AWS 기반 자율주행 모바일 로봇 파이프라인 워크샵",
  "language": "ko",
  "gitbook": "3.2.3",
  "structure": {
    "readme": "README.md",
    "summary": "SUMMARY.md"
  },
  "plugins": [
    "hints",
    "copy-code-button",
    "-sharing"
  ],
  "pluginsConfig": {
    "hints": {}
  }
}
```

- [ ] **Step 4: SUMMARY.md 생성 — GitBook 목차**

```markdown
# Summary

## 시작하기

* [워크샵 소개](README.md)
* [아키텍처 개요](content/architecture.md)
* [사전 준비](content/prerequisites.md)

## 0. 환경 설정 <a href="#setup" id="setup"></a>

* [환경 설정 개요](content/setup/README.md)
* [0-1. AWS 계정 및 네트워크 설정](content/setup/01-aws-account.md)
* [0-2. EC2 GPU 인스턴스 프로비저닝](content/setup/02-ec2-gpu.md)
* [0-3. NVIDIA NGC 컨테이너 환경](content/setup/03-ngc-container.md)
* [0-4. SageMaker 도메인 설정](content/setup/04-sagemaker.md)

## 1. Data — 합성 데이터 생성 <a href="#data" id="data"></a>

* [Data 단계 개요](content/data/README.md)
* [1-1. Isaac Sim 창고 환경 구성](content/data/01-isaac-sim-warehouse.md)
* [1-2. NVIDIA Cosmos로 시나리오 다양화](content/data/02-cosmos-scenario.md)
* [1-3. Isaac Replicator로 센서 데이터 수집](content/data/03-replicator-data.md)
* [1-4. 데이터 전처리 및 S3 업로드](content/data/04-preprocessing-s3.md)
* [Checkpoint: 학습용 데이터셋](content/data/checkpoint.md)

## 2. Model Training — 모델 학습 <a href="#training" id="training"></a>

* [Training 단계 개요](content/training/README.md)
* [2-1. 장애물 인식 모델 Fine-tuning](content/training/01-perception-sagemaker.md)
* [2-2. RL 기반 내비게이션 정책 학습](content/training/02-navigation-isaac-lab.md)
* [2-3. 모델 평가 및 아티팩트 관리](content/training/03-evaluation.md)
* [Checkpoint: 학습된 모델](content/training/checkpoint.md)

## 3. Simulation — 시뮬레이션 검증 <a href="#simulation" id="simulation"></a>

* [Simulation 단계 개요](content/simulation/README.md)
* [3-1. Isaac Sim에 학습된 모델 통합](content/simulation/01-model-integration.md)
* [3-2. 다양한 시나리오 테스트](content/simulation/02-scenario-testing.md)
* [3-3. 성능 벤치마크 및 실패 분석](content/simulation/03-benchmark.md)
* [Checkpoint: 검증된 모델](content/simulation/checkpoint.md)

## 4. Sim2Real — 실제 배포 파이프라인 <a href="#sim2real" id="sim2real"></a>

* [Sim2Real 단계 개요](content/sim2real/README.md)
* [4-1. TensorRT로 모델 최적화](content/sim2real/01-tensorrt-optimization.md)
* [4-2. Isaac ROS 배포 패키지 생성](content/sim2real/02-isaac-ros-package.md)
* [4-3. AWS IoT Greengrass 엣지 배포](content/sim2real/03-greengrass-deploy.md)
* [4-4. (선택) 도메인 적응 기법](content/sim2real/04-domain-adaptation.md)

## 마무리 <a href="#cleanup" id="cleanup"></a>

* [리캡 및 리소스 정리](content/cleanup/README.md)
* [다음 단계 및 참고 자료](content/cleanup/next-steps.md)
```

- [ ] **Step 5: README.md 생성 — 워크샵 홈페이지**

```markdown
# Physical AI on AWS Workshop

## 자율주행 모바일 로봇 파이프라인

창고 환경에서 자율이동로봇(AMR)이 목적지까지 자율주행하며 장애물을 회피하는 시스템을 구축합니다.

NVIDIA의 Physical AI 플랫폼과 AWS 클라우드를 활용하여 **Data → Model Training → Simulation → Sim2Real** 4단계 파이프라인을 직접 체험합니다.

### 무엇을 배우나요?

| 단계 | 내용 | NVIDIA | AWS |
|------|------|--------|-----|
| **Data** | 합성 데이터 생성 | Isaac Sim, Cosmos | EC2, S3 |
| **Training** | 모델 학습 | Isaac Lab, TAO | SageMaker |
| **Simulation** | 시뮬레이션 검증 | Isaac Sim, OmniGraph | EC2 g6e |
| **Sim2Real** | 엣지 배포 | TensorRT, Isaac ROS | IoT Greengrass |

### 대상

Physical AI를 처음 시작하는 엔지니어 (ML/로보틱스 기초 지식 보유 가정)

### 진행 방식

- **셀프페이스**: 자신의 속도에 맞춰 진행
- **End-to-End**: 각 단계의 출력이 다음 단계의 입력
- **Checkpoint 제공**: 각 단계별 사전 준비된 데이터/모델로 원하는 단계부터 시작 가능

### 시작하기

1. [아키텍처 개요](content/architecture.md)를 확인합니다
2. [사전 준비](content/prerequisites.md) 사항을 점검합니다
3. [환경 설정](content/setup/)부터 시작합니다
```

- [ ] **Step 6: 디렉토리 구조 생성**

```bash
mkdir -p content/{setup,data,training,simulation,sim2real,cleanup}
mkdir -p infra scripts lab/{data,training,simulation,sim2real} static/images
```

- [ ] **Step 7: 커밋**

```bash
git add .gitignore book.json SUMMARY.md README.md
git commit -m "feat: initialize GitBook project scaffolding"
```

---

## Task 2: 공통 콘텐츠 (아키텍처, 사전 준비)

**Files:**
- Create: `content/architecture.md`
- Create: `content/prerequisites.md`

- [ ] **Step 1: content/architecture.md 작성**

아키텍처 개요도 페이지. 전체 파이프라인 데이터 흐름 다이어그램, 각 단계별 사용 기술 스택 테이블, AWS 인프라 구성도를 포함. 스펙의 "Architecture Overview"와 "Data Flow" 섹션을 시각적 Markdown으로 변환.

핵심 내용:
- 4단계 파이프라인 개념도 (ASCII 또는 Mermaid)
- 데이터 흐름도: Isaac Sim → S3 → SageMaker → S3 → Isaac Sim → ECR → Greengrass
- AWS 인프라 구성도: VPC, EC2 (g5.2xlarge, g6e.4xlarge), SageMaker, S3, ECR, IoT
- NVIDIA 스택 매핑: Cosmos, Isaac Sim, Isaac Lab, Replicator, TAO, TensorRT, Isaac ROS
- 기술 스택 요약 테이블 (스펙의 Technology Stack Summary 포함)

- [ ] **Step 2: content/prerequisites.md 작성**

사전 준비 사항 페이지. 참가자가 워크샵 시작 전에 준비해야 할 항목들.

핵심 내용:
- AWS 계정 (관리자 권한 또는 필요 서비스 접근 가능)
- AWS CLI v2 설치 및 구성
- NVIDIA NGC 계정 및 API Key
- 기본 지식: Python, Linux CLI, ML 기초 개념, ROS2 기초 (선택)
- 비용 안내: 워크샵 진행 시 예상 AWS 비용, 리소스 정리 필수 강조
- GPU 인스턴스 서비스 할당량 확인 (g5, g6e)

- [ ] **Step 3: 커밋**

```bash
git add content/architecture.md content/prerequisites.md
git commit -m "feat: add architecture overview and prerequisites pages"
```

---

## Task 3: CloudFormation 인프라 템플릿

**Files:**
- Create: `infra/cfn-workshop-base.yaml`
- Create: `infra/cfn-ec2-gpu.yaml`
- Create: `infra/cfn-sagemaker.yaml`

- [ ] **Step 1: infra/cfn-workshop-base.yaml 작성**

기본 인프라 스택. 리소스:
- VPC (10.0.0.0/16) + 퍼블릭 서브넷 2개 (가용영역 분산)
- Internet Gateway + Route Table
- S3 버킷 (워크샵 데이터/모델 저장용, 버저닝 활성화)
- IAM Role: `PhysicalAIWorkshopRole` — EC2, SageMaker, S3, ECR, IoT Greengrass, IoT Core 접근
- IAM Instance Profile
- Security Group: SSH(22), NICE DCV(8443) 인바운드, 전체 아웃바운드

Parameters:
- `ProjectName` (Default: `pai-workshop`)
- `AllowedCidr` (Default: `0.0.0.0/0`, SSH/DCV 접근 제한용)

Outputs:
- VpcId, SubnetId, SecurityGroupId, S3BucketName, IAMRoleArn, InstanceProfileArn

- [ ] **Step 2: infra/cfn-ec2-gpu.yaml 작성**

EC2 GPU 인스턴스 스택. Parameters로 인스턴스 타입 선택 가능 (기본값 g5.2xlarge, g6e.4xlarge 선택 가능).

리소스:
- EC2 인스턴스 (NVIDIA GPU-Optimized AMI, 선택된 인스턴스 타입)
- EBS: gp3 200GB
- UserData: NICE DCV 설정, Docker 설치, NGC CLI 설치, nvidia-smi 확인
- Elastic IP

Parameters:
- `InstanceType` (AllowedValues: g5.2xlarge, g6e.4xlarge)
- `KeyPairName`
- `BaseStackName` (기본 인프라 스택 참조)
- `NgcApiKey` (NoEcho)

Outputs:
- InstanceId, PublicIp, DcvUrl

- [ ] **Step 3: infra/cfn-sagemaker.yaml 작성**

SageMaker 스택.

리소스:
- SageMaker Domain (VPC 모드)
- SageMaker User Profile
- SageMaker Execution Role (S3 접근, ECR 접근)

Parameters:
- `BaseStackName`

Outputs:
- DomainId, UserProfileName

- [ ] **Step 4: 커밋**

```bash
git add infra/
git commit -m "feat: add CloudFormation templates for workshop infrastructure"
```

---

## Task 4: 환경 검증 및 정리 스크립트

**Files:**
- Create: `scripts/verify_setup.sh`
- Create: `scripts/cleanup.sh`

- [ ] **Step 1: scripts/verify_setup.sh 작성**

EC2 인스턴스에서 실행. 각 항목을 체크하고 PASS/FAIL 출력:
- GPU 확인: `nvidia-smi` 실행, GPU 모델/VRAM 확인
- Docker 확인: `docker --version`, `docker info` (NVIDIA runtime)
- NGC CLI 확인: `ngc --version`
- Isaac Sim 컨테이너 확인: `docker images | grep isaac-sim`
- Python 환경 확인: `python3 --version`, pip packages
- AWS CLI 확인: `aws --version`, `aws sts get-caller-identity`
- S3 접근 확인: `aws s3 ls s3://<bucket-name>`
- 최종 요약: 전체 PASS 수/전체 체크 수

- [ ] **Step 2: scripts/cleanup.sh 작성**

워크샵 종료 후 리소스 정리:
- SageMaker 엔드포인트/노트북 인스턴스 종료
- EC2 인스턴스 종료
- S3 버킷 비우기 (확인 프롬프트 포함)
- CloudFormation 스택 삭제 (역순: sagemaker → ec2 → base)
- ECR 레포지토리 삭제
- IoT Greengrass 리소스 정리
- 최종 확인 메시지

- [ ] **Step 3: 커밋**

```bash
git add scripts/
git commit -m "feat: add setup verification and cleanup scripts"
```

---

## Task 5: Stage 0 — 환경 설정 콘텐츠

**Files:**
- Create: `content/setup/README.md`
- Create: `content/setup/01-aws-account.md`
- Create: `content/setup/02-ec2-gpu.md`
- Create: `content/setup/03-ngc-container.md`
- Create: `content/setup/04-sagemaker.md`

- [ ] **Step 1: content/setup/README.md 작성**

Stage 0 개요 페이지. 이 단계에서 무엇을 설정하는지, 소요 시간 예상 (30-45분), 완료 후 상태 설명.

- [ ] **Step 2: content/setup/01-aws-account.md 작성**

CloudFormation 기본 스택(`cfn-workshop-base.yaml`) 배포 가이드:
- AWS 콘솔에서 CloudFormation 스택 생성 절차 (스크린샷 위치 표시)
- Parameters 입력 안내
- 스택 생성 완료 확인
- Outputs 값 메모 안내

- [ ] **Step 3: content/setup/02-ec2-gpu.md 작성**

EC2 GPU 인스턴스 스택(`cfn-ec2-gpu.yaml`) 배포 + NICE DCV 접속:
- KeyPair 생성 절차
- CloudFormation 스택 배포 (InstanceType: g5.2xlarge)
- NICE DCV 클라이언트 설치 및 접속 방법
- `nvidia-smi`로 GPU 확인

- [ ] **Step 4: content/setup/03-ngc-container.md 작성**

NGC 계정 생성, API Key 발급, Docker 로그인, Isaac Sim 컨테이너 pull:
- NGC 웹사이트 가입 및 API Key 생성
- `docker login nvcr.io`
- `docker pull nvcr.io/nvidia/isaac-sim:4.5.0`
- Isaac Sim 컨테이너 실행 및 동작 확인
- Isaac Lab 설치: pip install in Isaac Sim Python 환경

- [ ] **Step 5: content/setup/04-sagemaker.md 작성**

SageMaker 스택 배포 및 Studio 접속:
- CloudFormation 스택 배포 (`cfn-sagemaker.yaml`)
- SageMaker Studio 접속 확인
- S3 버킷 접근 테스트

- [ ] **Step 6: verify_setup.sh 실행 안내 추가**

`04-sagemaker.md` 마지막에 환경 검증 스크립트 실행 안내:
```bash
cd ~/pai-ai-aws
bash scripts/verify_setup.sh
```
모든 항목 PASS 확인 후 다음 단계 진행.

- [ ] **Step 7: 커밋**

```bash
git add content/setup/
git commit -m "feat: add Stage 0 setup workshop content"
```

---

## Task 6: Stage 1 — Data 실습 코드

**Files:**
- Create: `lab/data/warehouse_scene.py`
- Create: `lab/data/cosmos_generate.py`
- Create: `lab/data/replicator_collect.py`
- Create: `lab/data/preprocess_upload.py`

- [ ] **Step 1: lab/data/warehouse_scene.py 작성**

Isaac Sim Python API를 사용한 창고 환경 구성 스크립트:
- Isaac Sim standalone 모드 초기화
- Warehouse USD 에셋 로드 (`omniverse://localhost/NVIDIA/Assets/Isaac/Environments/Warehouse/`)
- 장애물 배치: 선반(Shelf), 박스(Box), 팔레트(Pallet) — 랜덤 위치/회전
- Nova Carter 로봇 USD 모델 로드 및 시작 위치 설정
- 센서 추가: LiDAR (Rotating), RGB Camera, Depth Camera, IMU
- 환경 저장: `output/warehouse_scene.usd`

- [ ] **Step 2: lab/data/cosmos_generate.py 작성**

NVIDIA Cosmos API를 사용한 시나리오 다양화:
- 기본 창고 환경 이미지/비디오를 입력으로 Cosmos World Foundation Model 호출
- 변형 파라미터: 조명 조건, 장애물 배치, 바닥 텍스처
- 생성된 시나리오를 USD 또는 이미지 세트로 저장
- 생성 결과 미리보기 (썸네일 그리드)

- [ ] **Step 3: lab/data/replicator_collect.py 작성**

Isaac Sim Replicator를 사용한 자동 데이터 수집:
- Replicator 초기화 및 Writer 설정 (BasicWriter)
- Domain Randomization 설정:
  - 조명 강도/색온도 랜덤화
  - 장애물 위치/회전 랜덤화
  - 바닥 텍스처 랜덤화
- 로봇 랜덤 경로 생성 (waypoint 기반)
- 데이터 캡처: RGB + 2D Bounding Box + LiDAR + Depth + Odometry
- 출력 디렉토리 구조:
  ```
  output/dataset/
  ├── rgb/          # PNG 이미지
  ├── lidar/        # NPY 포인트 클라우드
  ├── depth/        # EXR depth 맵
  ├── bbox/         # JSON 바운딩 박스
  └── odometry/     # JSON 위치/속도
  ```
- 수집 프레임 수 설정 (기본 5000)

- [ ] **Step 4: lab/data/preprocess_upload.py 작성**

수집 데이터 전처리 및 S3 업로드:
- 데이터 검증: 파일 수 일치, 이미지 해상도 확인, NaN 체크
- 통계 시각화: 바운딩 박스 분포, 클래스 밸런스 히스토그램 (matplotlib)
- Train/Val/Test 분할 (70/15/15, 시드 고정)
- 매니페스트 JSON 생성:
  ```json
  {
    "train": ["rgb/00001.png", ...],
    "val": [...],
    "test": [...],
    "classes": ["shelf", "box", "pallet", "person", "forklift"],
    "total_frames": 5000,
    "split_ratio": "70/15/15"
  }
  ```
- `boto3`로 S3 업로드 (멀티파트, 프로그레스 바)
- 업로드 완료 확인: 파일 수 비교

- [ ] **Step 5: 커밋**

```bash
git add lab/data/
git commit -m "feat: add Stage 1 Data lab scripts"
```

---

## Task 7: Stage 1 — Data 워크샵 콘텐츠

**Files:**
- Create: `content/data/README.md`
- Create: `content/data/01-isaac-sim-warehouse.md`
- Create: `content/data/02-cosmos-scenario.md`
- Create: `content/data/03-replicator-data.md`
- Create: `content/data/04-preprocessing-s3.md`
- Create: `content/data/checkpoint.md`

- [ ] **Step 1: content/data/README.md 작성**

Stage 1 개요:
- 왜 합성 데이터가 중요한가 (실제 데이터 수집의 비용, 위험, 시간)
- Domain Randomization 개념 소개
- NVIDIA Cosmos World Foundation Model 소개
- 이 단계에서 생성할 것: 창고 환경 합성 데이터셋 (RGB, LiDAR, Depth, Annotations)
- 사용 기술: Isaac Sim, Cosmos, Replicator
- 사용 AWS: EC2 g5.2xlarge, S3

- [ ] **Step 2: content/data/01-isaac-sim-warehouse.md 작성**

실습 1-1 가이드. `lab/data/warehouse_scene.py` 실행을 안내:
- Isaac Sim 컨테이너 실행 방법
- 스크립트 설명 (각 섹션별 코드 블록 + 설명)
- 실행 명령어 및 예상 결과
- DCV를 통한 Isaac Sim UI 확인 (스크린샷 위치 표시)
- 직접 해보기: 장애물 종류/수량 변경해보기

- [ ] **Step 3: content/data/02-cosmos-scenario.md 작성**

실습 1-2 가이드. `lab/data/cosmos_generate.py` 실행 안내:
- Cosmos World Foundation Model 개념 설명
- API 호출 방식 및 파라미터 설명
- 실행 및 결과 확인
- 생성된 시나리오 비교 (기본 vs 변형)

- [ ] **Step 4: content/data/03-replicator-data.md 작성**

실습 1-3 가이드. `lab/data/replicator_collect.py` 실행 안내:
- Replicator 개념 및 Writer 설명
- Domain Randomization 각 항목 설명
- 데이터 수집 실행 및 모니터링
- 출력 디렉토리 구조 확인
- 수집된 데이터 샘플 시각화

- [ ] **Step 5: content/data/04-preprocessing-s3.md 작성**

실습 1-4 가이드. `lab/data/preprocess_upload.py` 실행 안내:
- 데이터 검증 결과 확인
- 통계 시각화 결과 해석
- S3 업로드 및 확인
- AWS 콘솔에서 S3 버킷 내용 확인

- [ ] **Step 6: content/data/checkpoint.md 작성**

Checkpoint 안내:
- 이 단계를 건너뛰고 싶은 경우 사전 제공 데이터셋 사용법
- S3 경로 및 다운로드/복사 명령어
- 데이터셋 구조 설명

- [ ] **Step 7: 커밋**

```bash
git add content/data/
git commit -m "feat: add Stage 1 Data workshop content"
```

---

## Task 8: Stage 2 — Training 실습 코드

**Files:**
- Create: `lab/training/perception_train.py`
- Create: `lab/training/perception_sagemaker.ipynb`
- Create: `lab/training/navigation_env.py`
- Create: `lab/training/navigation_train.py`

- [ ] **Step 1: lab/training/perception_train.py 작성**

SageMaker Training Job에서 실행될 학습 스크립트:
- argparse로 하이퍼파라미터 수신 (epochs, lr, batch_size, model_name)
- SageMaker 환경 변수로 데이터 경로 수신 (`SM_CHANNEL_TRAINING`, `SM_MODEL_DIR`)
- TAO Toolkit DetectNet 모델 로드 (사전학습 가중치)
- 데이터 로더: S3에서 가져온 RGB + bbox 데이터
- Fine-tuning 학습 루프
- 평가: mAP 계산
- 모델 저장: ONNX 포맷으로 `SM_MODEL_DIR`에 저장

- [ ] **Step 2: lab/training/perception_sagemaker.ipynb 작성**

SageMaker Studio에서 실행할 노트북:
- Cell 1: S3 데이터셋 확인 및 샘플 시각화
- Cell 2: SageMaker Estimator 설정 (TAO Toolkit 컨테이너, 하이퍼파라미터)
- Cell 3: Training Job 시작 (`estimator.fit()`)
- Cell 4: 학습 메트릭 시각화 (loss curve, mAP)
- Cell 5: 모델 아티팩트 다운로드 및 테스트 추론
- Cell 6: SageMaker Model Registry 등록

- [ ] **Step 3: lab/training/navigation_env.py 작성**

Isaac Lab RL 환경 정의:
- `ManagerBasedRLEnv` 상속
- Scene 설정: 창고 환경 USD + Nova Carter 로봇
- Observation: LiDAR 스캔 (360도, 256 rays), 목표 상대 위치 (dx, dy), 현재 속도 (v, omega)
- Action: 연속 공간 — 선속도 [-1, 1] m/s, 각속도 [-1, 1] rad/s
- Reward 함수:
  - 목표 접근 보상: `+1.0 * (prev_dist - curr_dist)`
  - 충돌 패널티: `-10.0`
  - 시간 패널티: `-0.01` per step
  - 목적지 도달 보너스: `+50.0`
- Termination: 충돌, 목적지 도달, 최대 스텝 (1000)
- Curriculum: 목표 거리를 점진적으로 증가

- [ ] **Step 4: lab/training/navigation_train.py 작성**

PPO 학습 스크립트:
- Isaac Lab + RSL_RL 프레임워크 사용
- 환경 설정: 512개 병렬 환경
- PPO 하이퍼파라미터: lr=3e-4, gamma=0.99, clip=0.2, epochs=5, mini_batches=4
- 학습 루프: 총 1000 iterations
- 로깅: TensorBoard (reward, episode length, success rate)
- Checkpoint 저장: 100 iteration마다
- 최종 모델 저장: PyTorch checkpoint → S3 업로드

- [ ] **Step 5: 커밋**

```bash
git add lab/training/
git commit -m "feat: add Stage 2 Training lab scripts"
```

---

## Task 9: Stage 2 — Training 워크샵 콘텐츠

**Files:**
- Create: `content/training/README.md`
- Create: `content/training/01-perception-sagemaker.md`
- Create: `content/training/02-navigation-isaac-lab.md`
- Create: `content/training/03-evaluation.md`
- Create: `content/training/checkpoint.md`

- [ ] **Step 1: content/training/README.md 작성**

Stage 2 개요:
- 두 가지 모델 트랙 (Perception + Navigation) 설명
- Foundation Model fine-tuning vs 처음부터 학습 비교
- RL 개념 간단 소개 (State, Action, Reward)
- SageMaker Managed Training의 이점

- [ ] **Step 2: content/training/01-perception-sagemaker.md 작성**

실습 2-1 가이드:
- SageMaker Studio에서 `perception_sagemaker.ipynb` 노트북 열기
- 각 Cell 실행 및 설명
- Training Job 모니터링 (콘솔 + CloudWatch)
- 학습 결과 해석 방법

- [ ] **Step 3: content/training/02-navigation-isaac-lab.md 작성**

실습 2-2 가이드:
- Isaac Lab 환경 설명 (`navigation_env.py` 코드 워크스루)
- Reward 함수 설계 의도 설명
- 학습 실행 (`navigation_train.py`)
- TensorBoard로 학습 곡선 모니터링
- 직접 해보기: reward 함수 수정해보기

- [ ] **Step 4: content/training/03-evaluation.md 작성**

실습 2-3 가이드:
- Perception 모델 테스트 셋 추론 시각화
- Navigation 정책 Isaac Lab 내 평가 (성공률, 충돌률)
- S3에 모델 아티팩트 저장
- SageMaker Model Registry 등록

- [ ] **Step 5: content/training/checkpoint.md 작성**

Checkpoint: 사전 학습된 모델 다운로드/사용 방법

- [ ] **Step 6: 커밋**

```bash
git add content/training/
git commit -m "feat: add Stage 2 Training workshop content"
```

---

## Task 10: Stage 3 — Simulation 실습 코드

**Files:**
- Create: `lab/simulation/integrate_models.py`
- Create: `lab/simulation/run_scenarios.py`
- Create: `lab/simulation/benchmark_report.py`

- [ ] **Step 1: lab/simulation/integrate_models.py 작성**

OmniGraph 파이프라인 구성 스크립트:
- Isaac Sim standalone 모드로 창고 환경 로드
- OmniGraph 생성:
  - LiDAR 센서 노드 → LiDAR 데이터 출력
  - Camera 센서 노드 → RGB 이미지 출력
  - ONNX Runtime 노드 (Perception 모델) → 바운딩 박스 출력
  - PyTorch 노드 (Navigation 정책) → 선속도/각속도 출력
  - Differential Controller 노드 → 모터 명령
- 목표 위치 설정 인터페이스
- 단일 에피소드 실행하여 파이프라인 연결 검증
- 결과: 로봇이 목표까지 주행하는 것을 DCV에서 확인

- [ ] **Step 2: lab/simulation/run_scenarios.py 작성**

시나리오 배치 실행 스크립트:
- 시나리오 정의 (JSON 설정):
  ```python
  SCENARIOS = [
      {"name": "empty_corridor", "difficulty": "easy", "obstacles": 0, "dynamic": False},
      {"name": "static_obstacles", "difficulty": "medium", "obstacles": 10, "dynamic": False},
      {"name": "dynamic_obstacles", "difficulty": "hard", "obstacles": 5, "dynamic": True},
      {"name": "narrow_passage", "difficulty": "hard", "passage_width": 1.2},
      {"name": "multi_waypoint", "difficulty": "hard", "waypoints": 5},
  ]
  ```
- 각 시나리오를 Headless 모드로 실행 (N회 반복, 기본 20회)
- 메트릭 수집: 성공/실패, 도달 시간, 충돌 횟수, 경로 길이
- 결과를 JSON으로 저장: `output/simulation_results.json`

- [ ] **Step 3: lab/simulation/benchmark_report.py 작성**

벤치마크 리포트 생성:
- `simulation_results.json` 로드
- 시나리오별 성공률, 평균 도달 시간, 충돌률 계산
- matplotlib 시각화: 시나리오별 성공률 바 차트, 도달 시간 box plot
- 실패 케이스 분석: 어떤 시나리오/조건에서 실패하는지 패턴
- HTML 리포트 생성 (테이블 + 차트 이미지 임베드)
- S3 업로드

- [ ] **Step 4: 커밋**

```bash
git add lab/simulation/
git commit -m "feat: add Stage 3 Simulation lab scripts"
```

---

## Task 11: Stage 3 — Simulation 워크샵 콘텐츠

**Files:**
- Create: `content/simulation/README.md`
- Create: `content/simulation/01-model-integration.md`
- Create: `content/simulation/02-scenario-testing.md`
- Create: `content/simulation/03-benchmark.md`
- Create: `content/simulation/checkpoint.md`

- [ ] **Step 1: content/simulation/README.md 작성**

Stage 3 개요:
- 시뮬레이션 검증의 필요성 (안전, 비용, 반복성)
- OmniGraph 개념 소개
- g6e.4xlarge (L40S) 인스턴스 사용 이유
- EC2 인스턴스 타입 변경 안내 (g5 → g6e.4xlarge)

- [ ] **Step 2: content/simulation/01-model-integration.md 작성**

실습 3-1 가이드:
- g6e.4xlarge 인스턴스 프로비저닝 (CloudFormation 파라미터 변경)
- `integrate_models.py` 코드 워크스루 (OmniGraph 구성)
- 실행 및 DCV에서 결과 확인
- 파이프라인 디버깅 팁

- [ ] **Step 3: content/simulation/02-scenario-testing.md 작성**

실습 3-2 가이드:
- 시나리오 매트릭스 설명
- `run_scenarios.py` 실행
- Headless 모드 vs GUI 모드 차이
- 실행 중 진행 상황 모니터링

- [ ] **Step 4: content/simulation/03-benchmark.md 작성**

실습 3-3 가이드:
- `benchmark_report.py` 실행
- 리포트 결과 해석 방법
- 실패 분석 방법론
- 직접 해보기: 시나리오 추가/수정

- [ ] **Step 5: content/simulation/checkpoint.md 작성**

Checkpoint: 사전 생성된 검증 모델 + 테스트 리포트

- [ ] **Step 6: 커밋**

```bash
git add content/simulation/
git commit -m "feat: add Stage 3 Simulation workshop content"
```

---

## Task 12: Stage 4 — Sim2Real 실습 코드

**Files:**
- Create: `lab/sim2real/convert_tensorrt.py`
- Create: `lab/sim2real/Dockerfile.isaac-ros`
- Create: `lab/sim2real/greengrass_component.json`
- Create: `lab/sim2real/deploy_greengrass.py`

- [ ] **Step 1: lab/sim2real/convert_tensorrt.py 작성**

TensorRT 변환 스크립트:
- Perception ONNX → TensorRT 엔진 변환 (FP16)
- Navigation ONNX → TensorRT 엔진 변환 (FP16)
- INT8 양자화 옵션 (calibration 데이터 사용)
- 변환 전후 벤치마크: latency (ms), throughput (FPS)
- 정확도 비교: ONNX vs TensorRT 추론 결과 diff
- 출력: `.engine` 파일 + 벤치마크 결과 JSON

- [ ] **Step 2: lab/sim2real/Dockerfile.isaac-ros 작성**

Isaac ROS 배포 Docker 이미지:
- Base: `nvcr.io/nvidia/isaac/ros:humble-aarch64` (Jetson용)
- ROS2 패키지 설치: isaac_ros_visual_slam, isaac_ros_object_detection, nav2
- TensorRT 모델 엔진 복사
- ROS2 launch 파일 복사
- Entrypoint: `ros2 launch` 실행

- [ ] **Step 3: lab/sim2real/greengrass_component.json 작성**

Greengrass 컴포넌트 레시피:
- ComponentName: `com.workshop.isaac-ros-navigation`
- ComponentVersion: `1.0.0`
- Manifests: Docker 컨테이너 (ECR URI)
- Lifecycle: Install (docker pull), Run (docker run with GPU), Shutdown
- Artifacts: S3에서 모델 아티팩트 다운로드
- DependsOn: aws.greengrass.DockerApplicationManager

- [ ] **Step 4: lab/sim2real/deploy_greengrass.py 작성**

Greengrass 배포 스크립트 (boto3):
- Greengrass Core 디바이스 등록 (시뮬레이션용)
- 컴포넌트 버전 생성 (레시피 업로드)
- 배포 생성 (타겟 디바이스/그룹)
- 배포 상태 모니터링
- OTA 업데이트 시뮬레이션: 모델 버전 변경 → 재배포

- [ ] **Step 5: 커밋**

```bash
git add lab/sim2real/
git commit -m "feat: add Stage 4 Sim2Real lab scripts"
```

---

## Task 13: Stage 4 — Sim2Real 워크샵 콘텐츠

**Files:**
- Create: `content/sim2real/README.md`
- Create: `content/sim2real/01-tensorrt-optimization.md`
- Create: `content/sim2real/02-isaac-ros-package.md`
- Create: `content/sim2real/03-greengrass-deploy.md`
- Create: `content/sim2real/04-domain-adaptation.md`

- [ ] **Step 1: content/sim2real/README.md 작성**

Stage 4 개요:
- Sim2Real 갭 개념
- 모델 최적화의 필요성 (클라우드 GPU vs 엣지 디바이스)
- Isaac ROS와 ROS2 생태계
- AWS IoT Greengrass를 통한 엣지 배포 아키텍처

- [ ] **Step 2: content/sim2real/01-tensorrt-optimization.md 작성**

실습 4-1 가이드:
- TensorRT 개념 (그래프 최적화, 양자화)
- `convert_tensorrt.py` 실행
- FP16 vs INT8 변환 결과 비교
- 벤치마크 결과 해석 (latency, throughput, accuracy)
- Isaac Sim에서 TensorRT 모델 재검증

- [ ] **Step 3: content/sim2real/02-isaac-ros-package.md 작성**

실습 4-2 가이드:
- Isaac ROS 아키텍처 설명
- Dockerfile 워크스루
- Docker 이미지 빌드 및 ECR 푸시
- 로컬 테스트 (컨테이너 실행 확인)

- [ ] **Step 4: content/sim2real/03-greengrass-deploy.md 작성**

실습 4-3 가이드:
- IoT Greengrass 개념 (Core, Component, Deployment)
- `greengrass_component.json` 레시피 설명
- `deploy_greengrass.py` 실행
- 배포 상태 모니터링 (AWS 콘솔)
- OTA 업데이트 시나리오 실습
- 텔레메트리 확인 (IoT Core MQTT)

- [ ] **Step 5: content/sim2real/04-domain-adaptation.md 작성**

선택 실습 4-4:
- Sim2Real 갭의 3가지 원인 (시각적, 물리적, 센서)
- Domain Randomization (Stage 1에서 이미 적용한 내용 리캡)
- Real data fine-tuning 개념 및 접근법
- Transfer learning 전략
- 추가 학습 자료 링크

- [ ] **Step 6: 커밋**

```bash
git add content/sim2real/
git commit -m "feat: add Stage 4 Sim2Real workshop content"
```

---

## Task 14: 마무리 콘텐츠

**Files:**
- Create: `content/cleanup/README.md`
- Create: `content/cleanup/next-steps.md`

- [ ] **Step 1: content/cleanup/README.md 작성**

리캡 및 리소스 정리:
- 4단계 파이프라인 리캡 (각 단계에서 무엇을 했는지 요약)
- 전체 데이터 흐름 복습
- 리소스 정리 절차 (`scripts/cleanup.sh` 실행 안내)
- 비용 발생 방지를 위한 체크리스트

- [ ] **Step 2: content/cleanup/next-steps.md 작성**

다음 단계 및 참고 자료:
- 실물 로봇으로 확장하기 (Nova Carter, JetBot 구매 가이드)
- NVIDIA Isaac 공식 문서 링크
- AWS Robotics 블로그/사례 링크
- 커뮤니티: NVIDIA Developer Forum, ROS Discourse
- 고급 주제: 멀티 로봇 Fleet Management, Digital Twin
- 피드백 설문 링크 (placeholder URL)

- [ ] **Step 3: 커밋**

```bash
git add content/cleanup/
git commit -m "feat: add cleanup and next-steps content"
```

---

## Task 15: 최종 통합 및 검증

- [ ] **Step 1: SUMMARY.md의 모든 링크가 실제 파일과 일치하는지 확인**

```bash
# SUMMARY.md에서 링크 추출하고 파일 존재 확인
grep -oP '\(([^)]+\.md)\)' SUMMARY.md | tr -d '()' | while read f; do
  [ -f "$f" ] && echo "OK: $f" || echo "MISSING: $f"
done
```

- [ ] **Step 2: 모든 lab/ 스크립트에 실행 권한 부여**

```bash
chmod +x scripts/*.sh
```

- [ ] **Step 3: GitBook 로컬 빌드 테스트**

```bash
npx gitbook-cli build
```
빌드 에러가 없는지 확인.

- [ ] **Step 4: 전체 파일 목록 확인**

```bash
find . -name "*.md" -o -name "*.py" -o -name "*.yaml" -o -name "*.json" -o -name "*.sh" -o -name "*.ipynb" | sort
```
스펙의 GitBook Structure와 대조.

- [ ] **Step 5: 최종 커밋**

```bash
git add -A
git commit -m "feat: complete Physical AI on AWS Workshop v1.0"
```
