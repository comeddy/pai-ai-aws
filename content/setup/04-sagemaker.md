# 04. SageMaker 설정

CloudFormation으로 SageMaker 도메인을 배포하고, 워크샵 환경 전체를 검증합니다.

---

## CloudFormation 스택 배포

### 1단계: 스택 생성

1. [CloudFormation 콘솔](https://console.aws.amazon.com/cloudformation/)로 이동합니다.
2. **스택 생성** → **새 리소스 사용** 을 선택합니다.
3. 템플릿 파일 업로드:

```
infra/cfn-sagemaker.yaml
```

### 2단계: 파라미터 입력

| 파라미터 | 설명 | 권장값 |
|----------|------|--------|
| **Stack name** | 스택 이름 | `pai-workshop-sagemaker` |
| **BaseStackName** | 기본 인프라 스택 이름 | `pai-workshop-base` |

### 3단계: 배포 완료 대기

- IAM 리소스 생성 승인 체크박스를 선택하고 **전송(Submit)** 합니다.
- 약 **5-10분** 소요됩니다.
- 스택 상태가 **CREATE_COMPLETE** 가 될 때까지 기다립니다.

---

## SageMaker Studio 접속 확인

1. [SageMaker 콘솔](https://console.aws.amazon.com/sagemaker/)로 이동합니다.
2. 좌측 메뉴에서 **Studio** 를 클릭합니다.
3. 도메인이 생성되어 있는지 확인합니다.
4. 사용자 프로필을 선택하고 **Studio 열기(Open Studio)** 를 클릭합니다.
5. SageMaker Studio UI가 정상적으로 로드되는지 확인합니다.

{% hint style="info" %}
SageMaker Studio가 처음 열릴 때 JupyterServer 앱이 시작되므로 **1-2분** 정도 추가 대기가 필요할 수 있습니다.
{% endhint %}

---

## S3 버킷 접근 테스트

SageMaker Studio 터미널 또는 EC2 인스턴스에서 S3 버킷에 정상적으로 접근할 수 있는지 확인합니다.

### Studio 터미널에서 확인

1. SageMaker Studio에서 **파일(File)** → **새로 만들기(New)** → **터미널(Terminal)** 을 엽니다.
2. 아래 명령어를 실행합니다:

```bash
# S3 버킷 목록 확인
aws s3 ls s3://<S3BucketName>
```

`<S3BucketName>`은 `pai-workshop-base` 스택의 Outputs에서 확인한 버킷 이름으로 대체합니다.

```bash
# 테스트 파일 업로드/다운로드
echo "hello workshop" > /tmp/test.txt
aws s3 cp /tmp/test.txt s3://<S3BucketName>/test.txt
aws s3 cp s3://<S3BucketName>/test.txt /tmp/test-download.txt
cat /tmp/test-download.txt
```

`hello workshop`이 출력되면 S3 접근이 정상입니다.

---

## 전체 환경 검증

EC2 GPU 인스턴스에 접속하여 모든 환경이 올바르게 설정되었는지 자동 검증 스크립트를 실행합니다.

```bash
cd ~/pai-ai-aws
bash scripts/verify_setup.sh
```

스크립트가 아래 항목들을 자동으로 검증합니다:

- NVIDIA GPU 드라이버 및 `nvidia-smi` 작동
- Docker 및 NVIDIA Container Toolkit 설치 상태
- NGC 레지스트리 로그인 상태
- Isaac Sim 컨테이너 이미지 존재 여부
- AWS CLI 설정 및 S3 접근 권한
- Python 환경 및 주요 패키지

### 예상 결과

```
============================================================
  PAI Workshop - Environment Verification
============================================================

[PASS] NVIDIA GPU driver detected
[PASS] Docker is running
[PASS] NVIDIA Container Toolkit installed
[PASS] NGC registry login valid
[PASS] Isaac Sim container image found
[PASS] AWS CLI configured
[PASS] S3 bucket accessible

============================================================
  Result: All checks PASSED
============================================================
```

{% hint style="danger" %}
**FAIL** 항목이 있다면 해당 단계로 돌아가서 문제를 해결한 후 다시 검증 스크립트를 실행하세요. 모든 항목이 **PASS** 여야 다음 단계를 진행할 수 있습니다.
{% endhint %}

---

{% hint style="success" %}
**축하합니다!** Stage 0 환경 설정이 모두 완료되었습니다. AWS 인프라, GPU 인스턴스, NVIDIA 소프트웨어 스택, SageMaker가 모두 준비되었습니다. 이제 [Stage 1: 시뮬레이션](../simulation/)으로 진행하여 Isaac Sim에서 로봇 시뮬레이션 환경을 구축하겠습니다.
{% endhint %}
