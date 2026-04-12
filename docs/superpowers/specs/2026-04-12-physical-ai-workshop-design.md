# Physical AI on AWS Workshop — Design Spec

## Overview

- **Title:** Physical AI on AWS Workshop — 자율주행 모바일 로봇 파이프라인
- **Scenario:** 창고 환경에서 AMR(자율이동로봇)이 지정된 목적지까지 자율주행하며 장애물을 회피하는 시스템 구축
- **Target Audience:** Physical AI를 처음 시작하는 엔지니어 (ML/로보틱스 기초 지식 보유 가정)
- **Format:** GitBook 기반 셀프페이스 워크샵
- **Robot Platform:** 시뮬레이션 전용 (실물 로봇 불필요)
- **Core Task:** 실내 내비게이션 + 장애물 회피
- **Approach:** End-to-End 파이프라인 (각 단계 출력이 다음 단계 입력, checkpoint 데이터 제공)

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    Physical AI on AWS Workshop                   │
├────────────┬────────────┬─────────────────┬─────────────────────┤
│  Stage 1   │  Stage 2   │    Stage 3      │      Stage 4        │
│   Data     │  Training  │   Simulation    │     Sim2Real        │
├────────────┼────────────┼─────────────────┼─────────────────────┤
│ Isaac Sim  │ SageMaker  │   Isaac Sim     │ TensorRT            │
│ Cosmos     │ Isaac Lab  │   OmniGraph     │ Isaac ROS           │
│ Replicator │ TAO Toolkit│                 │ IoT Greengrass      │
├────────────┼────────────┼─────────────────┼─────────────────────┤
│ EC2 g5.2xl │ SageMaker  │ EC2 g6e.4xlarge │ EC2 g5.2xlarge      │
│ S3         │ EC2 g5.2xl │                 │ ECR, IoT Core       │
└────────────┴────────────┴─────────────────┴─────────────────────┘
```

## Data Flow

```
Isaac Sim (창고환경) + Cosmos (시나리오 다양화)
    │
    ▼ RGB, LiDAR, Depth, Odometry, Annotations
S3 (학습 데이터셋)
    │
    ├──▶ SageMaker Training (Perception: 장애물 인식)
    └──▶ Isaac Lab on EC2 (Navigation: RL 정책)
            │
            ▼ ONNX + PyTorch checkpoint
         S3 (모델 아티팩트)
            │
            ▼
         Isaac Sim on EC2 g6e.4xlarge (시뮬레이션 검증)
            │
            ▼ 검증된 모델
         TensorRT 최적화 → Isaac ROS 패키징 → ECR
            │
            ▼
         IoT Greengrass (엣지 배포)
```

## GitBook Structure

```
Physical AI on AWS Workshop
│
├── Home
│   ├── 워크샵 소개
│   ├── 아키텍처 개요도
│   └── 사전 준비 (Prerequisites)
│
├── 0. 환경 설정 (Setup)
│   ├── 0-1. AWS 계정 및 네트워크 설정
│   ├── 0-2. EC2 GPU 인스턴스 프로비저닝
│   ├── 0-3. NVIDIA NGC 컨테이너 환경
│   └── 0-4. SageMaker 도메인 설정
│
├── 1. Data — 합성 데이터 생성
│   ├── 1-1. Isaac Sim 창고 환경 구성
│   ├── 1-2. NVIDIA Cosmos로 시나리오 다양화
│   ├── 1-3. Isaac Replicator로 센서 데이터 수집
│   ├── 1-4. 데이터 전처리 및 S3 업로드
│   └── Checkpoint: 학습용 데이터셋
│
├── 2. Model Training — 모델 학습
│   ├── 2-1. 장애물 인식 모델 Fine-tuning (SageMaker)
│   ├── 2-2. RL 기반 내비게이션 정책 학습 (Isaac Lab)
│   ├── 2-3. 모델 평가 및 아티팩트 관리
│   └── Checkpoint: 학습된 모델 아티팩트
│
├── 3. Simulation — 시뮬레이션 검증
│   ├── 3-1. Isaac Sim에 학습된 모델 통합
│   ├── 3-2. 다양한 시나리오 테스트
│   ├── 3-3. 성능 벤치마크 및 실패 분석
│   └── Checkpoint: 검증된 모델 + 테스트 결과
│
├── 4. Sim2Real — 실제 배포 파이프라인
│   ├── 4-1. TensorRT로 모델 최적화
│   ├── 4-2. Isaac ROS 배포 패키지 생성
│   ├── 4-3. AWS IoT Greengrass 엣지 배포 파이프라인
│   └── 4-4. (선택) 도메인 적응 기법
│
└── 마무리
    ├── 전체 파이프라인 리캡
    ├── 리소스 정리 (Clean Up)
    └── 다음 단계 및 참고 자료
```

## Stage 0: 환경 설정 (Setup)

### 목표
워크샵 전체에서 사용할 AWS 인프라와 NVIDIA 소프트웨어 스택 준비

### 실습 상세

**0-1. AWS 계정 및 네트워크 설정**
- IAM 역할 생성 (EC2, SageMaker, S3, IoT Greengrass 권한)
- VPC + 퍼블릭 서브넷 구성
- Security Group (SSH, NICE DCV 포트 오픈)

**0-2. EC2 GPU 인스턴스 프로비저닝**
- g5.2xlarge, AMI: NVIDIA GPU-Optimized AMI
- NICE DCV 원격 데스크톱 접속 설정

**0-3. NVIDIA NGC 컨테이너 환경**
- NGC API Key 발급 및 설정
- Isaac Sim 컨테이너 pull & 실행 확인
- Isaac Lab 설치 확인

**0-4. SageMaker 도메인 설정**
- SageMaker Studio 도메인 생성
- S3 버킷 생성
- SageMaker 실행 역할 권한 설정

### 제공 자료
- CloudFormation 템플릿 (원클릭 인프라 프로비저닝)
- 환경 검증 스크립트 (`verify_setup.sh`)

## Stage 1: Data — 합성 데이터 생성

### 목표
Isaac Sim + NVIDIA Cosmos를 활용해 AMR 자율주행 학습용 합성 데이터셋 생성

### AWS 인프라
- EC2 g5.2xlarge + S3

### NVIDIA 스택
- Isaac Sim, Cosmos, Replicator

### 실습 상세

**1-1. Isaac Sim 창고 환경 구성**
- Warehouse 환경 에셋 로드
- 장애물 배치 (선반, 박스, 팔레트)
- AMR 로봇 모델 (Nova Carter) 배치
- 센서 구성: LiDAR, RGB 카메라, Depth 카메라, IMU

**1-2. NVIDIA Cosmos로 시나리오 다양화**
- Cosmos World Foundation Model로 변형 시나리오 생성
  - 조명 변화 (주간/야간/비상등)
  - 장애물 배치 변형
  - 바닥 재질/텍스처 변형
- 생성된 시나리오 품질 검토

**1-3. Isaac Replicator로 센서 데이터 수집**
- 자동 데이터 수집 파이프라인 구성
- 수집 데이터: RGB 이미지 + 바운딩 박스, LiDAR 포인트 클라우드, 오도메트리
- Domain Randomization 적용

**1-4. 데이터 전처리 및 S3 업로드**
- 데이터 검증 및 통계 시각화
- Train/Val/Test 분할
- S3 업로드 + 매니페스트 JSON 생성

### Checkpoint
- S3에 저장된 학습용 데이터셋 (사전 생성본 제공)

### 핵심 학습 포인트
- 합성 데이터의 중요성 (비용/위험 절감)
- Domain Randomization의 Sim2Real 갭 축소 원리
- Cosmos vs 수동 Domain Randomization

## Stage 2: Model Training — 모델 학습

### 목표
합성 데이터로 Perception 모델과 Navigation 정책을 학습

### AWS 인프라
- SageMaker (Perception), EC2 g5.2xlarge + Isaac Lab (Navigation)

### NVIDIA 스택
- TAO Toolkit, Isaac Lab

### 두 가지 모델 트랙

| 트랙 | 목적 | 방식 | 환경 |
|------|------|------|------|
| Perception | 장애물 탐지/분류 | Foundation Model Fine-tuning | SageMaker |
| Navigation | 경로 계획/회피 정책 | Reinforcement Learning (PPO) | EC2 + Isaac Lab |

### 실습 상세

**2-1. 장애물 인식 모델 Fine-tuning (SageMaker)**
- TAO Toolkit 사전학습 모델 로드 (DetectNet 등)
- S3 데이터셋 연결
- Hyperparameter 구성 및 SageMaker Training Job 실행
- 학습 모니터링 (CloudWatch, SageMaker Experiments)
- 평가: mAP, Precision/Recall

**2-2. RL 기반 내비게이션 정책 학습 (Isaac Lab)**
- Isaac Lab Gym-style 환경 구성
- 태스크 정의:
  - Observation: LiDAR 스캔, 목표 위치, 현재 속도
  - Action: 선속도, 각속도
  - Reward: 목표 접근 +, 충돌 -, 시간 패널티
- PPO 알고리즘 학습 (수백 개 병렬 환경)
- TensorBoard 모니터링

**2-3. 모델 평가 및 아티팩트 관리**
- Perception: 테스트 셋 추론 결과 시각화
- Navigation: 성공률/충돌률 측정
- S3에 모델 아티팩트 저장
- SageMaker Model Registry 버전 등록

### Checkpoint
- Perception 모델: ONNX 포맷 (사전 학습본 제공)
- Navigation 정책: PyTorch checkpoint (사전 학습본 제공)

### 핵심 학습 포인트
- Foundation Model fine-tuning의 효율성
- 시뮬레이션 RL 학습의 이점 (안전, 병렬화, 리셋)
- SageMaker Managed Training의 운영 이점

## Stage 3: Simulation — 시뮬레이션 검증

### 목표
학습된 모델을 Isaac Sim에 통합하여 다양한 시나리오에서 성능 검증

### AWS 인프라
- EC2 g6e.4xlarge (L40S 48GB VRAM)

### NVIDIA 스택
- Isaac Sim, OmniGraph

### 실습 상세

**3-1. Isaac Sim에 학습된 모델 통합**
- OmniGraph 기반 로봇 제어 파이프라인 구성
  - 센서 → Perception 모델 → Navigation 정책 → 모터 제어
- ONNX/PyTorch 모델 로드 및 노드 연결
- 단일 시나리오에서 파이프라인 연결 테스트

**3-2. 다양한 시나리오 테스트**

| 시나리오 | 난이도 | 설명 |
|---------|--------|------|
| 빈 복도 주행 | Easy | 장애물 없이 직선 주행 |
| 정적 장애물 회피 | Medium | 박스/팔레트 회피 |
| 동적 장애물 회피 | Hard | 이동하는 사람/포크리프트 회피 |
| 좁은 통로 통과 | Hard | 로봇 폭 수준의 좁은 공간 |
| 다중 목적지 순회 | Hard | 여러 지점 순서 방문 |

- 도메인 랜덤화 적용 테스트
- Headless 모드 배치 자동 실행

**3-3. 성능 벤치마크 및 실패 분석**
- 메트릭: 성공률, 평균 도달 시간, 충돌 횟수, 경로 효율성
- 실패 케이스 녹화 및 리플레이
- 결과 리포트 생성 → S3 저장

### Checkpoint
- 검증된 모델 + 테스트 결과 리포트 (사전 생성본 제공)

### 핵심 학습 포인트
- 시뮬레이션 검증이 실제 테스트 전에 필수인 이유
- OmniGraph 기반 모듈형 파이프라인 구성
- 체계적 테스트 매트릭스 설계

## Stage 4: Sim2Real — 실제 배포 파이프라인

### 목표
검증된 모델을 엣지 배포 가능한 형태로 최적화하고 AWS 배포 파이프라인 구성

### AWS 인프라
- EC2 g5.2xlarge, ECR, IoT Greengrass, IoT Core

### NVIDIA 스택
- TensorRT, Isaac ROS

### 실습 상세

**4-1. TensorRT로 모델 최적화**
- ONNX → TensorRT 변환
- FP16/INT8 양자화 적용
- 변환 전후 추론 속도 비교 (latency, throughput)
- 정확도 손실 확인 (mAP 비교)
- Navigation 정책도 TensorRT 변환
- Isaac Sim에서 최적화된 모델 재검증

**4-2. Isaac ROS 배포 패키지 생성**
- 배포 ROS2 그래프 구성:
  - Isaac ROS Visual SLAM
  - Isaac ROS Object Detection (TensorRT 모델)
  - Isaac ROS Nav2
- Docker 컨테이너 패키징
- ECR에 컨테이너 이미지 푸시

**4-3. AWS IoT Greengrass 엣지 배포 파이프라인**
- Greengrass Core 디바이스 설정 (시뮬레이션 에뮬레이션)
- 컴포넌트 정의:
  - Isaac ROS 컨테이너 컴포넌트
  - 모델 아티팩트 컴포넌트 (S3 자동 다운로드)
  - 텔레메트리 수집 컴포넌트 (IoT Core 전송)
- 배포 생성 및 실행
- OTA 모델 업데이트 시나리오 시연

**4-4. (선택) 도메인 적응 기법**
- Sim2Real 갭 주요 원인 (시각적, 물리적, 센서 노이즈)
- 대응 기법: Domain Randomization, Real data fine-tuning, Transfer learning

### Checkpoint
- ECR의 배포용 컨테이너 이미지
- Greengrass 배포 구성 파일

### 핵심 학습 포인트
- TensorRT 최적화의 엣지 실시간 추론 영향 (10x+ 속도 향상)
- 클라우드 → 엣지 배포 전체 파이프라인
- OTA 업데이트로 지속적 모델 개선 루프

## Technology Stack Summary

| 단계 | NVIDIA | AWS | 역할 |
|------|--------|-----|------|
| Setup | NGC Container | EC2 (g5.2xlarge), SageMaker | 인프라 |
| Data | Isaac Sim, Cosmos, Replicator | S3, EC2 g5.2xlarge | 합성 데이터 |
| Training | Isaac Lab, TAO Toolkit | SageMaker Training, EC2 g5.2xlarge | 모델 학습 |
| Simulation | Isaac Sim, OmniGraph | EC2 g6e.4xlarge | 검증 |
| Sim2Real | TensorRT, Isaac ROS | EC2 g5.2xlarge, ECR, IoT Greengrass | 배포 |

## Provided Assets per Stage

각 단계 시작점에 checkpoint 데이터를 제공하여 앞 단계를 건너뛰고도 진행 가능:

| 단계 | Checkpoint 내용 | 포맷 |
|------|----------------|------|
| Stage 1 출력 | 창고 환경 합성 데이터셋 | S3 (이미지, LiDAR, 어노테이션, 매니페스트 JSON) |
| Stage 2 출력 | 학습된 Perception + Navigation 모델 | ONNX, PyTorch checkpoint |
| Stage 3 출력 | 검증된 모델 + 테스트 리포트 | S3 (모델 + JSON 리포트) |

## Infrastructure Provisioning

- **CloudFormation 템플릿**: 원클릭 인프라 프로비저닝 (VPC, EC2, SageMaker, S3, IAM)
- **환경 검증 스크립트**: `verify_setup.sh` — GPU, Docker, NGC, Isaac Sim 상태 확인
- **비용 참고**: 워크샵 전체 인프라 예상 비용 안내 포함 (리소스 정리 필수 강조)
