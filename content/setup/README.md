# Stage 0: 환경 설정

AWS 인프라와 NVIDIA 소프트웨어 스택을 준비하는 단계입니다.

---

## 이 단계의 목표

- AWS 클라우드 인프라(VPC, S3, IAM 등) 기본 리소스 배포
- EC2 GPU 인스턴스 생성 및 NVIDIA 드라이버 확인
- NGC 컨테이너 레지스트리 접근 및 Isaac Sim 환경 구성
- SageMaker 도메인 설정으로 모델 학습 환경 준비

## 소요 시간

약 **30-45분** (CloudFormation 스택 배포 대기 시간 포함)

## 완료 후 상태

- EC2 GPU 인스턴스(g5.2xlarge) + NICE DCV 원격 데스크톱 접속 가능
- NVIDIA Isaac Sim / Isaac Lab 컨테이너 실행 준비 완료
- SageMaker Studio 접속 가능
- S3 버킷을 통한 데이터 및 모델 아티팩트 공유 준비 완료

---

## 실습 단계

| 단계 | 제목 | 설명 |
|------|------|------|
| [01](01-aws-account.md) | AWS 기본 인프라 배포 | CloudFormation으로 VPC, S3, IAM 등 기본 리소스를 생성합니다. |
| [02](02-ec2-gpu.md) | EC2 GPU 인스턴스 배포 | GPU 인스턴스를 생성하고 NICE DCV로 원격 접속합니다. |
| [03](03-ngc-container.md) | NGC + Isaac Sim 컨테이너 | NGC에서 Isaac Sim 컨테이너를 Pull하고 실행을 확인합니다. |
| [04](04-sagemaker.md) | SageMaker 설정 | SageMaker Studio 도메인을 배포하고 환경 전체를 검증합니다. |

{% hint style="info" %}
각 단계는 순서대로 진행해야 합니다. 이전 단계의 CloudFormation 스택 출력값이 다음 단계의 입력 파라미터로 사용됩니다.
{% endhint %}
