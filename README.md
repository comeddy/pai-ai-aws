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
