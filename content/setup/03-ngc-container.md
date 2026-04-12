# 03. NGC + Isaac Sim 컨테이너

NVIDIA NGC(GPU Cloud) 컨테이너 레지스트리에서 Isaac Sim 컨테이너를 Pull하고 실행을 확인합니다.

---

## NGC 계정 및 API Key

{% hint style="info" %}
[사전 준비 사항](../prerequisites.md)에서 NGC 계정과 API Key를 이미 발급받았다면 이 섹션을 건너뛰고 **Docker 로그인** 단계로 이동하세요.
{% endhint %}

### NGC 계정 생성

1. [NGC 웹사이트](https://ngc.nvidia.com/)에 접속합니다.
2. **Sign Up** 을 클릭하여 계정을 생성합니다 (무료).
3. 이메일 인증을 완료합니다.

### API Key 생성

1. NGC에 로그인한 후 우측 상단의 프로필 아이콘을 클릭합니다.
2. **Setup** 을 선택합니다.
3. **API Key** 섹션에서 **Generate API Key** 를 클릭합니다.
4. 생성된 API Key를 안전한 곳에 복사하여 저장합니다.

{% hint style="warning" %}
API Key는 생성 시 한 번만 표시됩니다. 분실한 경우 새로 생성해야 합니다.
{% endhint %}

---

## Docker 로그인

EC2 GPU 인스턴스에 접속한 상태에서, NGC 컨테이너 레지스트리에 로그인합니다.

```bash
docker login nvcr.io
```

로그인 프롬프트가 표시되면 아래와 같이 입력합니다:

| 항목 | 입력값 |
|------|--------|
| **Username** | `$oauthtoken` (문자 그대로 입력) |
| **Password** | NGC API Key |

또는 한 줄 명령어로 로그인할 수 있습니다:

```bash
echo "<NGC_API_KEY>" | docker login nvcr.io --username '$oauthtoken' --password-stdin
```

성공 시 `Login Succeeded` 메시지가 출력됩니다.

---

## Isaac Sim 컨테이너 Pull

Isaac Sim 컨테이너 이미지를 다운로드합니다. 이미지 크기가 크므로 **10-15분** 정도 소요될 수 있습니다.

```bash
docker pull nvcr.io/nvidia/isaac-sim:4.5.0
```

{% hint style="info" %}
CloudFormation으로 EC2를 배포했다면 UserData 스크립트에서 이미 Pull이 완료되었을 수 있습니다. `docker images` 명령으로 확인하세요.
{% endhint %}

---

## Isaac Sim 실행 확인

컨테이너가 정상적으로 작동하는지 확인합니다.

```bash
docker run --gpus all --rm -it \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -e DISPLAY=$DISPLAY \
  nvcr.io/nvidia/isaac-sim:4.5.0 \
  ./isaac-sim.sh --check
```

정상적으로 실행되면 GPU 정보, 드라이버 버전, 시스템 요구 사항 등의 체크 결과가 출력됩니다. 모든 항목이 **PASS** 인지 확인합니다.

---

## Isaac Lab 설치 및 확인

Isaac Lab은 Isaac Sim 위에서 동작하는 로봇 학습 프레임워크입니다. 정상 설치 여부를 확인합니다.

```bash
docker run --gpus all --rm -it \
  nvcr.io/nvidia/isaac-sim:4.5.0 bash -c \
  "pip install isaacsim-lab && python -c 'import isaaclab; print(isaaclab.__version__)'"
```

버전 정보가 출력되면 Isaac Lab이 정상적으로 설치된 것입니다.

{% hint style="info" %}
Isaac Lab 버전은 Isaac Sim 4.5.0과 호환되는 버전이 자동으로 설치됩니다. 설치 과정에서 의존성 패키지도 함께 설치되므로 몇 분 정도 소요될 수 있습니다.
{% endhint %}

---

## 문제 해결

### Docker 권한 오류

```
Got permission denied while trying to connect to the Docker daemon socket
```

해결: 현재 사용자를 docker 그룹에 추가합니다.

```bash
sudo usermod -aG docker $USER
newgrp docker
```

### GPU 미인식

```
docker: Error response from daemon: could not select device driver "" with capabilities: [[gpu]]
```

해결: NVIDIA Container Toolkit이 설치되어 있는지 확인합니다.

```bash
nvidia-ctk --version
sudo systemctl restart docker
```

---

## 다음 단계

Isaac Sim 환경이 준비되었습니다. [04. SageMaker 설정](04-sagemaker.md)으로 진행하세요.
