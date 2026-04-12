# 아키텍처 개요

이 페이지에서는 NVIDIA + AWS 자율주행 로봇 워크샵의 전체 아키텍처를 설명합니다. 합성 데이터 생성부터 엣지 배포까지 4단계 파이프라인을 통해 시뮬레이션-투-리얼(Sim2Real) 워크플로를 구현합니다.

---

## 전체 파이프라인 개념도

아래 다이어그램은 워크샵의 4단계 파이프라인을 보여줍니다.

```mermaid
flowchart LR
    subgraph Stage1["Stage 1: Data — 합성 데이터 생성"]
        A1[Isaac Sim<br/>창고 환경 구성] --> A2[Cosmos<br/>시나리오 다양화]
        A2 --> A3[Replicator<br/>센서 데이터 수집]
        A3 --> A4[S3<br/>학습 데이터셋 저장]
    end

    subgraph Stage2["Stage 2: Training — 모델 학습"]
        B1[SageMaker Training<br/>장애물 인식 모델]
        B2[Isaac Lab on EC2<br/>내비게이션 RL 정책]
        B1 --> B3[S3<br/>모델 아티팩트]
        B2 --> B3
    end

    subgraph Stage3["Stage 3: Simulation — 시뮬레이션 검증"]
        C1[Isaac Sim on EC2<br/>g6e.4xlarge]
        C1 --> C2[시나리오 테스트<br/>& 벤치마크]
    end

    subgraph Stage4["Stage 4: Sim2Real — 실제 배포"]
        D1[TensorRT<br/>모델 최적화]
        D2[Isaac ROS<br/>배포 패키지]
        D3[ECR<br/>컨테이너 레지스트리]
        D4[IoT Greengrass<br/>엣지 배포]
        D1 --> D2 --> D3 --> D4
    end

    Stage1 --> Stage2
    Stage2 --> Stage3
    Stage3 --> Stage4

    style Stage1 fill:#e8f5e9,stroke:#2e7d32
    style Stage2 fill:#e3f2fd,stroke:#1565c0
    style Stage3 fill:#fff3e0,stroke:#e65100
    style Stage4 fill:#fce4ec,stroke:#c62828
```

---

## 데이터 흐름도

각 단계에서 생성되는 데이터와 아티팩트의 흐름을 상세하게 보여줍니다.

```mermaid
flowchart TD
    subgraph DataGen["데이터 생성"]
        IS[Isaac Sim<br/>창고 환경] -->|RGB, LiDAR,<br/>Depth, Odometry| RAW[원시 센서 데이터]
        CO[Cosmos<br/>시나리오 다양화] -->|조명, 텍스처,<br/>객체 배치 변경| RAW
        RAW -->|Annotations<br/>바운딩 박스, 세그멘테이션| DS[전처리된 데이터셋]
    end

    DS -->|업로드| S3_DATA[("S3<br/>학습 데이터셋<br/>s3://workshop-data/")]

    subgraph Training["모델 학습"]
        S3_DATA --> SM[SageMaker Training<br/>Perception 모델<br/>Fine-tuning]
        S3_DATA --> IL[Isaac Lab on EC2<br/>Navigation RL<br/>정책 학습]
        SM -->|ONNX 모델| CKPT[모델 체크포인트]
        IL -->|PyTorch 체크포인트| CKPT
    end

    CKPT -->|업로드| S3_MODEL[("S3<br/>모델 아티팩트<br/>s3://workshop-models/")]

    subgraph Validation["시뮬레이션 검증"]
        S3_MODEL --> SIM[Isaac Sim on EC2<br/>g6e.4xlarge]
        SIM -->|성공률, 충돌률,<br/>경로 효율성 평가| REPORT[검증 리포트]
    end

    subgraph Deploy["Sim2Real 배포"]
        S3_MODEL --> TRT[TensorRT 최적화<br/>FP16/INT8 변환]
        TRT --> IROS[Isaac ROS<br/>배포 패키지 생성]
        IROS --> ECR[("ECR<br/>컨테이너 이미지")]
        ECR --> GG[IoT Greengrass<br/>엣지 디바이스 배포]
    end

    REPORT -.->|검증 통과 시| Deploy
```

---

## 기술 스택 요약

각 단계에서 사용하는 NVIDIA 기술과 AWS 서비스를 정리합니다.

| 단계 | NVIDIA 기술 | AWS 서비스 | 역할 |
|------|------------|-----------|------|
| **Setup** (환경 설정) | NGC Container | EC2 (g5.2xlarge), SageMaker | GPU 인프라 프로비저닝 및 컨테이너 환경 구성 |
| **Data** (합성 데이터) | Isaac Sim, Cosmos, Replicator | S3, EC2 g5.2xlarge | 합성 창고 환경에서 다양한 센서 데이터 생성 |
| **Training** (모델 학습) | Isaac Lab, TAO Toolkit | SageMaker Training, EC2 g5.2xlarge | 인식 모델 Fine-tuning 및 RL 내비게이션 정책 학습 |
| **Simulation** (시뮬레이션) | Isaac Sim, OmniGraph | EC2 g6e.4xlarge | 학습된 모델의 시뮬레이션 환경 통합 검증 |
| **Sim2Real** (실제 배포) | TensorRT, Isaac ROS | EC2 g5.2xlarge, ECR, IoT Greengrass | 모델 최적화 및 엣지 디바이스 배포 |

### 주요 기술 설명

- **Isaac Sim**: NVIDIA Omniverse 기반 로봇 시뮬레이션 플랫폼. 물리적으로 정확한 센서 데이터 생성
- **Cosmos**: 도메인 랜덤화를 통한 시나리오 다양화 도구
- **Replicator**: 합성 데이터 생성 및 어노테이션 자동화 프레임워크
- **Isaac Lab**: GPU 가속 RL 학습 환경 (Isaac Sim 위에 구축)
- **TAO Toolkit**: 사전 학습 모델 Fine-tuning 프레임워크
- **TensorRT**: 추론 최적화 엔진 (FP16/INT8 변환)
- **Isaac ROS**: ROS2 기반 로봇 소프트웨어 배포 프레임워크

---

## AWS 인프라 구성도

워크샵에서 사용하는 AWS 인프라의 전체 구성을 보여줍니다.

```mermaid
flowchart TB
    subgraph VPC["VPC (10.0.0.0/16)"]
        subgraph PubSubnet["Public Subnet (10.0.1.0/24)"]
            EC2_G5["EC2 g5.2xlarge<br/>- Isaac Sim (데이터 생성)<br/>- Isaac Lab (RL 학습)<br/>- TensorRT & Isaac ROS"]
            EC2_G6E["EC2 g6e.4xlarge<br/>- Isaac Sim (시뮬레이션 검증)<br/>- 고성능 렌더링"]
        end
    end

    IGW[Internet Gateway] --> VPC

    subgraph SageMakerEnv["SageMaker"]
        SM_DOMAIN[SageMaker Domain]
        SM_TRAIN[SageMaker Training Job<br/>ml.g5.2xlarge]
    end

    subgraph Storage["스토리지"]
        S3_DATA[("S3 Bucket<br/>학습 데이터셋")]
        S3_MODEL[("S3 Bucket<br/>모델 아티팩트")]
    end

    subgraph ContainerReg["컨테이너"]
        NGC[("NGC<br/>NVIDIA 컨테이너")]
        ECR_REG[("ECR<br/>배포 이미지")]
    end

    subgraph IoT["IoT 서비스"]
        GG_CORE[IoT Greengrass Core]
        GG_COMP[Greengrass Component<br/>Isaac ROS + TensorRT]
    end

    subgraph Access["접속"]
        DCV[NICE DCV<br/>원격 데스크톱]
        SSH[SSH 접속]
    end

    %% 연결
    EC2_G5 <--> S3_DATA
    EC2_G5 <--> S3_MODEL
    SM_TRAIN <--> S3_DATA
    SM_TRAIN <--> S3_MODEL
    EC2_G6E <--> S3_MODEL
    EC2_G5 --> ECR_REG
    ECR_REG --> GG_COMP
    GG_CORE --> GG_COMP
    NGC -.->|이미지 Pull| EC2_G5
    NGC -.->|이미지 Pull| EC2_G6E
    Access --> EC2_G5
    Access --> EC2_G6E

    style VPC fill:#f0f4ff,stroke:#1a237e
    style PubSubnet fill:#e8eaf6,stroke:#3949ab
    style Storage fill:#e8f5e9,stroke:#2e7d32
    style IoT fill:#fff3e0,stroke:#e65100
```

### 인프라 핵심 사항

| 리소스 | 인스턴스 타입 | 용도 | 예상 비용 |
|--------|-------------|------|----------|
| EC2 (데이터 생성 & 학습) | g5.2xlarge | Isaac Sim, Isaac Lab, TensorRT | ~$1.2/hr |
| EC2 (시뮬레이션 검증) | g6e.4xlarge | Isaac Sim 고성능 렌더링 | ~$2.4/hr |
| SageMaker Training | ml.g5.2xlarge | Perception 모델 학습 | ~$1.5/hr |
| S3 | - | 데이터 및 모델 저장 | 사용량 기반 |
| ECR | - | 컨테이너 이미지 저장 | 사용량 기반 |

> **참고**: 워크샵 완료 후 반드시 모든 리소스를 정리하여 불필요한 비용 발생을 방지하세요. 자세한 내용은 [리소스 정리](../content/cleanup/README.md) 페이지를 참조하세요.

---

## 다음 단계

- [사전 준비 사항](prerequisites.md)을 확인하고 워크샵에 필요한 환경을 준비하세요.
- [환경 설정](setup/README.md)으로 이동하여 AWS 인프라를 구성하세요.
