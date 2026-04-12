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
