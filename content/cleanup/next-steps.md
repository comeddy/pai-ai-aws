# 다음 단계 및 참고 자료

워크샵에서 배운 내용을 바탕으로 더 깊이 있는 학습과 실물 로봇 적용을 위한 가이드입니다.

---

## 실물 로봇으로 확장하기

워크샵에서 시뮬레이션으로 검증한 모델과 파이프라인을 실물 로봇에 배포할 수 있습니다.

### NVIDIA Nova Carter

- NVIDIA의 **레퍼런스 AMR(Autonomous Mobile Robot) 플랫폼**
- Jetson AGX Orin 기반, Isaac ROS 네이티브 지원
- 워크샵에서 만든 Navigation + Perception 파이프라인을 직접 배포 가능
- 2개의 스테레오 카메라, 3D LiDAR, IMU 등 풍부한 센서 탑재
- [Nova Carter 공식 페이지](https://developer.nvidia.com/nova-carter)

### NVIDIA JetBot / JetRacer

- **교육용 소형 로봇** 플랫폼
- Jetson Nano/Orin Nano 기반의 저비용 개발 환경
- 워크샵의 Perception 모델을 경량화하여 배포 가능
- 오픈소스 하드웨어/소프트웨어로 커스터마이징 용이
- [JetBot GitHub](https://github.com/NVIDIA-AI-IOT/jetbot)

### 배포 방법

워크샵에서 구축한 파이프라인을 실물 로봇에 적용하는 일반적인 절차:

```mermaid
graph TD
    A[워크샵 모델<br/>S3 아티팩트] --> B[TensorRT 최적화<br/>타겟 디바이스용]
    B --> C[Isaac ROS 패키징<br/>Docker 컨테이너]
    C --> D{배포 방식 선택}
    D --> E[AWS IoT Greengrass<br/>OTA 배포]
    D --> F[직접 배포<br/>Docker Pull]
    E --> G[실물 로봇<br/>Jetson 디바이스]
    F --> G

    style A fill:#ff9900,color:#fff
    style B fill:#76b900,color:#fff
    style C fill:#76b900,color:#fff
    style E fill:#ff9900,color:#fff
    style G fill:#232f3e,color:#fff
```

{% hint style="info" %}
실물 로봇 배포 시에는 TensorRT 최적화를 **타겟 디바이스의 GPU 아키텍처**에 맞게 다시 수행해야 합니다. (예: Jetson AGX Orin은 Ampere 아키텍처)
{% endhint %}

---

## 더 깊이 배우기

### NVIDIA Isaac Platform

| 리소스 | 설명 | 링크 |
|--------|------|------|
| **Isaac Sim 공식 문서** | USD 기반 로봇 시뮬레이션 환경 | [docs.omniverse.nvidia.com/isaacsim](https://docs.omniverse.nvidia.com/isaacsim/latest/index.html) |
| **Isaac Lab 튜토리얼** | 강화학습 기반 로봇 학습 프레임워크 | [isaac-sim.github.io/IsaacLab](https://isaac-sim.github.io/IsaacLab/) |
| **Isaac ROS 가이드** | GPU 가속 ROS 2 패키지 모음 | [nvidia-isaac-ros.github.io](https://nvidia-isaac-ros.github.io/) |
| **Isaac Perceptor** | 3D 환경 인식 파이프라인 | [developer.nvidia.com/isaac/perceptor](https://developer.nvidia.com/isaac/perceptor) |
| **Cosmos 모델** | World Foundation Model for Physical AI | [developer.nvidia.com/cosmos](https://developer.nvidia.com/cosmos) |

### AWS Robotics & IoT

| 리소스 | 설명 | 링크 |
|--------|------|------|
| **AWS RoboMaker** | 클라우드 기반 로봇 시뮬레이션 서비스 | [aws.amazon.com/robomaker](https://aws.amazon.com/robomaker/) |
| **AWS IoT Greengrass 개발자 가이드** | 엣지 컴퓨팅 및 ML 추론 배포 | [docs.aws.amazon.com/greengrass](https://docs.aws.amazon.com/greengrass/v2/developerguide/) |
| **Amazon SageMaker** | ML 모델 학습 및 배포 | [docs.aws.amazon.com/sagemaker](https://docs.aws.amazon.com/sagemaker/) |
| **AWS re:Post Physical AI 카테고리** | 커뮤니티 Q&A 및 기술 토론 | [repost.aws](https://repost.aws/) |

---

## 고급 주제

워크샵의 기본 파이프라인을 확장할 수 있는 고급 주제들입니다.

### 멀티 로봇 Fleet Management

- 다수의 AMR을 동시에 관리하고 작업을 분배하는 시스템
- **NVIDIA Isaac Mission Dispatch**: 중앙 집중식 임무 할당
- **AWS IoT Fleet Hub**: 대규모 디바이스 모니터링
- VDA5050 표준 기반 통합 가능

### Digital Twin (Omniverse)

- **NVIDIA Omniverse**를 활용한 실시간 Digital Twin 구축
- 실제 창고의 3D 디지털 복제본 생성
- 센서 데이터와 시뮬레이션의 실시간 동기화
- 운영 최적화 및 예측 유지보수에 활용

### Foundation Model for Robotics

- **GR00T (Generalist Robot 00 Technology)**: 범용 휴머노이드 로봇 Foundation Model
- **Cosmos**: 물리 세계를 이해하는 World Foundation Model
- **Isaac GR00T N1**: 휴머노이드 로봇 추론 모델
- Foundation Model 기반의 Few-shot/Zero-shot 로봇 학습

### Sim2Real 고급 기법

- **GAN 기반 Domain Adaptation**: 합성 데이터와 실제 데이터 간 도메인 갭 줄이기
- **Domain Randomization 고급**: 물리 파라미터, 센서 노이즈 랜덤화
- **System Identification**: 시뮬레이션 파라미터를 실제 환경에 맞게 튜닝
- **Progressive Training**: 점진적으로 현실에 가까운 시뮬레이션으로 전이

---

## 커뮤니티

학습을 계속하고 다른 개발자들과 교류할 수 있는 커뮤니티입니다.

| 커뮤니티 | 설명 | 링크 |
|----------|------|------|
| **NVIDIA Developer Forum** | Isaac, Omniverse, Jetson 관련 기술 토론 | [forums.developer.nvidia.com](https://forums.developer.nvidia.com/) |
| **ROS Discourse** | ROS 커뮤니티 공식 포럼 | [discourse.ros.org](https://discourse.ros.org/) |
| **AWS re:Post** | AWS 기술 커뮤니티 Q&A | [repost.aws](https://repost.aws/) |
| **NVIDIA Jetson Community** | Jetson 개발자 커뮤니티 | [forums.developer.nvidia.com/c/agx-autonomous-machines/jetson](https://forums.developer.nvidia.com/c/agx-autonomous-machines/jetson/) |

---

## 피드백

{% hint style="success" %}
이 워크샵이 도움이 되셨나요? 여러분의 피드백은 더 나은 콘텐츠를 만드는 데 큰 도움이 됩니다!
{% endhint %}

**피드백을 보내주세요:**

- 워크샵 내용에 대한 의견
- 개선 사항 제안
- 추가로 다루었으면 하는 주제

[피드백 링크](https://github.com/pai-ai-aws/feedback/issues/new)

{% hint style="info" %}
워크샵 자료는 지속적으로 업데이트됩니다. GitHub 레포지토리를 **Star**하시면 업데이트 알림을 받으실 수 있습니다.
{% endhint %}
