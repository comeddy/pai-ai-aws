# 02. EC2 GPU 인스턴스 배포

CloudFormation으로 NVIDIA GPU가 장착된 EC2 인스턴스를 배포하고, NICE DCV 원격 데스크톱으로 접속합니다.

---

## 사전 준비: Key Pair 생성

EC2 인스턴스에 SSH로 접속하려면 Key Pair가 필요합니다. 기존에 사용 중인 Key Pair가 있다면 이 단계를 건너뛰세요.

1. [EC2 콘솔](https://console.aws.amazon.com/ec2/)로 이동합니다.
2. 좌측 메뉴에서 **네트워크 및 보안(Network & Security)** → **키 페어(Key Pairs)** 를 클릭합니다.
3. **키 페어 생성(Create key pair)** 을 클릭합니다.
4. 아래와 같이 설정합니다:
   - **이름**: `pai-workshop-key`
   - **키 페어 유형**: RSA
   - **프라이빗 키 파일 형식**: `.pem` (macOS/Linux) 또는 `.ppk` (Windows PuTTY)
5. **키 페어 생성** 을 클릭하면 프라이빗 키 파일이 자동 다운로드됩니다.

```bash
# 다운로드된 키 파일 권한 설정 (macOS/Linux)
chmod 400 ~/Downloads/pai-workshop-key.pem
```

---

## CloudFormation 스택 배포

### 1단계: 스택 생성

1. [CloudFormation 콘솔](https://console.aws.amazon.com/cloudformation/)로 이동합니다.
2. **스택 생성** → **새 리소스 사용** 을 선택합니다.
3. 템플릿 파일 업로드:

```
infra/cfn-ec2-gpu.yaml
```

### 2단계: 파라미터 입력

| 파라미터 | 설명 | 권장값 |
|----------|------|--------|
| **Stack name** | 스택 이름 | `pai-workshop-gpu` |
| **InstanceType** | GPU 인스턴스 유형 | `g5.2xlarge` (기본값) |
| **KeyPairName** | 위에서 생성한 키 페어 | `pai-workshop-key` |
| **BaseStackName** | 이전 단계의 기본 스택 이름 | `pai-workshop-base` |
| **NgcApiKey** | NVIDIA NGC API 키 | (사전 준비에서 발급받은 키) |

{% hint style="info" %}
**NgcApiKey**는 NoEcho 파라미터이므로 입력 후 콘솔에 표시되지 않습니다. [사전 준비 사항](../prerequisites.md)에서 NGC API Key를 미리 발급받으세요.
{% endhint %}

### 3단계: 배포 완료 대기

- IAM 리소스 생성 승인 체크박스를 선택하고 **전송(Submit)** 합니다.
- 약 **5-10분** 소요됩니다 (GPU 인스턴스 초기화 포함).
- 스택 **Outputs** 탭에서 `PublicIP`와 `InstanceId`를 메모합니다.

---

## NICE DCV로 원격 데스크톱 접속

NICE DCV는 AWS에서 제공하는 고성능 원격 디스플레이 프로토콜로, GPU 가속 그래픽을 지원합니다.

### DCV 클라이언트 설치

아래 링크에서 운영체제에 맞는 NICE DCV 클라이언트를 다운로드하여 설치합니다:

- [NICE DCV 클라이언트 다운로드](https://download.nice-dcv.com/)

### DCV 접속

1. NICE DCV 클라이언트를 실행합니다.
2. 접속 주소를 입력합니다:

```
https://<PublicIP>:8443
```

3. **인증서 경고**가 표시되면 **신뢰(Trust)** 를 클릭합니다 (self-signed 인증서 사용).
4. 로그인 정보:
   - **Username**: `ec2-user`
   - **Password**: CloudFormation Outputs에서 확인한 비밀번호 또는 인스턴스 ID

{% hint style="warning" %}
Self-signed 인증서를 사용하므로 브라우저/클라이언트에서 보안 경고가 표시됩니다. 이는 워크샵 환경에서는 정상이며, 경고를 무시하고 진행하면 됩니다.
{% endhint %}

---

## SSH 접속 (대안)

GUI가 필요 없는 작업이라면 SSH로도 접속할 수 있습니다.

```bash
ssh -i ~/Downloads/pai-workshop-key.pem ec2-user@<PublicIP>
```

{% hint style="info" %}
`<PublicIP>`는 CloudFormation 스택 Outputs 탭에서 확인할 수 있습니다. 또는 EC2 콘솔에서 인스턴스를 선택하여 퍼블릭 IPv4 주소를 확인하세요.
{% endhint %}

---

## GPU 확인

인스턴스에 접속한 후, GPU가 정상적으로 인식되는지 확인합니다.

```bash
nvidia-smi
```

아래와 유사한 출력이 표시되어야 합니다:

```
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 550.xx.xx    Driver Version: 550.xx.xx    CUDA Version: 12.x                 |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|=========================================+========================+======================|
|   0  NVIDIA A10G                    On  | 00000000:00:1E.0  Off |                    0 |
|  0%   25C    P8              16W / 300W |       0MiB / 23028MiB |      0%      Default |
+-----------------------------------------+------------------------+----------------------+
```

{% hint style="info" %}
**g5.2xlarge** 인스턴스는 NVIDIA A10G GPU (24GB VRAM)를 탑재하고 있습니다. Isaac Sim 및 학습 워크로드에 충분한 성능을 제공합니다.
{% endhint %}

---

## 다음 단계

GPU 인스턴스가 준비되었습니다. [03. NGC + Isaac Sim 컨테이너](03-ngc-container.md)로 진행하세요.
