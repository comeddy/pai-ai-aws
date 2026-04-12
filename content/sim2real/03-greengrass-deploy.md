# 실습 4-3: AWS IoT Greengrass 엣지 배포

ECR에 업로드한 Isaac ROS Docker 이미지를 AWS IoT Greengrass를 통해 엣지 디바이스에 배포합니다. 이 워크샵에서는 EC2 인스턴스를 Greengrass Core Device로 에뮬레이션하여 실습합니다.

---

## IoT Greengrass 개념

AWS IoT Greengrass는 엣지 디바이스에서 클라우드 기능을 실행할 수 있게 해주는 서비스입니다.

| 개념 | 설명 |
|------|------|
| **Core Device** | Greengrass 런타임이 설치된 엣지 디바이스입니다. 이 워크샵에서는 EC2 인스턴스가 Core Device 역할을 합니다. |
| **Component** | 배포 단위입니다. Docker 컨테이너, Lambda 함수, 또는 스크립트가 될 수 있습니다. |
| **Deployment** | 하나 이상의 컴포넌트를 Core Device에 배포하는 작업입니다. |
| **Recipe** | 컴포넌트의 메타데이터, 의존성, 실행 방법을 정의하는 JSON/YAML 파일입니다. |

### 배포 흐름

```
┌─────────────┐    1. 컴포넌트 등록     ┌──────────────────┐
│  개발자 PC   │──────────────────────→│  AWS IoT         │
│             │                        │  Greengrass      │
│  Recipe +   │    2. 배포 생성         │  (클라우드)       │
│  Docker 이미지│──────────────────────→│                  │
└─────────────┘                        └────────┬─────────┘
                                                │
                                       3. OTA 배포 (MQTT)
                                                │
                                                ▼
                                       ┌──────────────────┐
                                       │  Core Device     │
                                       │  (EC2 / Jetson)  │
                                       │                  │
                                       │  ┌────────────┐  │
                                       │  │ Isaac ROS  │  │
                                       │  │ Container  │  │
                                       │  └────────────┘  │
                                       └──────────────────┘
```

---

## EC2를 Greengrass Core로 에뮬레이션

{% hint style="info" %}
이 워크샵에서는 실제 Jetson 디바이스 대신 EC2 인스턴스에 Greengrass 런타임을 설치하여 엣지 배포를 시뮬레이션합니다. 배포 과정과 명령어는 실제 디바이스와 동일합니다.
{% endhint %}

워크샵 CloudFormation 스택에서 이미 Greengrass Core가 설치된 EC2 인스턴스를 프로비저닝했습니다. 다음 단계에서는 이 인스턴스에 Isaac ROS 컴포넌트를 배포합니다.

---

## Greengrass 컴포넌트 레시피

`lab/sim2real/config/greengrass_component.json` 파일이 컴포넌트의 배포 사양을 정의합니다.

```json
{
  "RecipeFormatVersion": "2020-01-25",
  "ComponentName": "com.pai.workshop.isaac-ros-nav",
  "ComponentVersion": "1.0.0",
  "ComponentDescription": "Isaac ROS Navigation Stack with TensorRT models",
  "ComponentPublisher": "PAI Workshop",
  "ComponentDependencies": {
    "aws.greengrass.DockerApplicationManager": {
      "VersionRequirement": ">=2.0.0"
    },
    "aws.greengrass.TokenExchangeService": {
      "VersionRequirement": ">=2.0.0"
    }
  },
  "Manifests": [
    {
      "Platform": { "os": "linux", "architecture": "amd64" },
      "Lifecycle": {
        "install": {
          "Script": "docker pull {artifacts:path}/isaac-ros-nav:1.0.0"
        },
        "run": {
          "Script": "docker run --rm --gpus all --network host -v /dev:/dev pai-workshop/isaac-ros-nav:1.0.0"
        },
        "shutdown": {
          "Script": "docker stop $(docker ps -q --filter ancestor=pai-workshop/isaac-ros-nav:1.0.0)"
        }
      },
      "Artifacts": [
        {
          "URI": "docker:${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/pai-workshop/isaac-ros-nav:1.0.0"
        }
      ]
    }
  ]
}
```

| 필드 | 설명 |
|------|------|
| **ComponentDependencies** | Docker Application Manager와 Token Exchange Service가 필요합니다. Greengrass가 ECR에서 이미지를 풀링하기 위해 사용됩니다. |
| **Lifecycle.install** | Docker 이미지를 풀링합니다. |
| **Lifecycle.run** | GPU 접근(`--gpus all`)과 호스트 네트워크를 사용하여 컨테이너를 실행합니다. |
| **Artifacts** | ECR에 저장된 Docker 이미지의 URI입니다. |

---

## 디바이스 등록 및 배포

`lab/sim2real/deploy_greengrass.py` 스크립트를 사용하여 3단계로 배포합니다.

### 1단계: 디바이스 등록

```bash
python lab/sim2real/deploy_greengrass.py \
  --action register \
  --thing-name pai-robot-001
```

```
[INFO] Registering IoT Thing: pai-robot-001
[INFO] Creating Thing Group: pai-workshop-robots
[INFO] Associating Greengrass Core Device...
[INFO] Thing registered successfully
[INFO] Thing ARN: arn:aws:iot:us-west-2:123456789012:thing/pai-robot-001
```

### 2단계: 컴포넌트 배포

```bash
python lab/sim2real/deploy_greengrass.py \
  --action deploy \
  --thing-name pai-robot-001
```

```
[INFO] Creating Greengrass deployment...
[INFO] Target: arn:aws:iot:us-west-2:123456789012:thing/pai-robot-001
[INFO] Component: com.pai.workshop.isaac-ros-nav (1.0.0)
[INFO] Deployment created: d-abc12345
[INFO] Waiting for deployment to complete...
[INFO] Status: IN_PROGRESS (pulling Docker image)...
[INFO] Status: IN_PROGRESS (starting container)...
[INFO] Deployment COMPLETED successfully
```

### 3단계: 상태 확인

```bash
python lab/sim2real/deploy_greengrass.py \
  --action status \
  --thing-name pai-robot-001
```

```
============================================================
Device Status: pai-robot-001
------------------------------------------------------------
  Greengrass Core:     HEALTHY
  Component Status:
    com.pai.workshop.isaac-ros-nav (1.0.0): RUNNING
  Docker Container:    UP (pid: 12345)
  GPU Usage:           34% (NVIDIA L40S)
  Memory Usage:        4.2 GB / 32 GB
  ROS2 Nodes Active:   4/4
    - visual_slam_node:    ACTIVE
    - detectnet_node:      ACTIVE
    - nav2_costmap:        ACTIVE
    - nav2_controller:     ACTIVE
============================================================
```

---

## AWS 콘솔에서 배포 모니터링

AWS Management Console에서도 배포 상태를 확인할 수 있습니다.

1. **AWS IoT Greengrass 콘솔** 접속
2. 좌측 메뉴에서 **Core devices** 선택
3. `pai-robot-001` 디바이스 클릭
4. **Deployments** 탭에서 배포 상태 확인
5. **Components** 탭에서 실행 중인 컴포넌트 확인

---

## OTA 모델 업데이트

새로운 모델을 학습한 후, OTA(Over-The-Air)로 엣지 디바이스의 모델을 업데이트합니다.

```bash
python lab/sim2real/deploy_greengrass.py \
  --action update-model \
  --thing-name pai-robot-001 \
  --model-version 1.1.0
```

```
[INFO] Updating model to version 1.1.0
[INFO] Pushing updated Docker image to ECR...
[INFO] Creating new deployment with updated component...
[INFO] Deployment created: d-def67890
[INFO] Rolling update in progress...
[INFO] Old container stopped gracefully
[INFO] New container started with model v1.1.0
[INFO] Health check passed
[INFO] Model update COMPLETED
```

### 업데이트 과정

```
1. 새 TensorRT 모델을 포함한 Docker 이미지 빌드
2. ECR에 새 버전(1.1.0) 태그로 푸시
3. Greengrass 컴포넌트 레시피의 버전 업데이트
4. 새 Deployment 생성 → Core Device가 자동으로 감지
5. 기존 컨테이너 종료 → 새 컨테이너 시작 (다운타임 최소화)
```

---

## 텔레메트리 확인

로봇의 상태 데이터를 AWS IoT Core MQTT를 통해 실시간으로 확인합니다.

### IoT Core MQTT Test Client 사용

1. AWS IoT Core 콘솔에서 **MQTT test client** 접속
2. 구독 토픽: `pai-workshop/pai-robot-001/telemetry`
3. 수신되는 메시지 예시:

```json
{
  "device_id": "pai-robot-001",
  "timestamp": "2026-04-12T10:45:00Z",
  "robot_state": {
    "position": {"x": 12.3, "y": 5.7, "z": 0.0},
    "orientation": {"yaw": 1.57},
    "linear_velocity": 0.8,
    "angular_velocity": 0.05
  },
  "model_performance": {
    "perception_latency_ms": 1.9,
    "navigation_latency_ms": 1.3,
    "fps": 472,
    "objects_detected": 3
  },
  "system_health": {
    "gpu_utilization": 34,
    "gpu_temperature": 52,
    "memory_used_gb": 4.2,
    "cpu_utilization": 28
  }
}
```

| 필드 | 설명 |
|------|------|
| **robot_state** | 로봇의 현재 위치, 방향, 속도 정보 |
| **model_performance** | TensorRT 모델의 추론 지연시간과 FPS |
| **system_health** | GPU/CPU 사용률, 온도, 메모리 등 시스템 상태 |

---

## 실제 Jetson 디바이스에서의 배포 차이점

{% hint style="info" %}
**실제 Jetson 디바이스 배포 시 차이점**

이 워크샵에서는 EC2에서 에뮬레이션하지만, 실제 Jetson 디바이스에 배포할 때는 다음 사항이 달라집니다.

| 항목 | 워크샵 (EC2) | 실제 (Jetson) |
|------|-------------|---------------|
| Docker 이미지 | x86_64 아키텍처 | **aarch64** 아키텍처 (크로스 빌드 필요) |
| GPU 접근 | `--gpus all` | `--runtime nvidia` (NVIDIA Container Runtime) |
| 센서 연결 | 시뮬레이션 센서 | USB/CSI 카메라, LiDAR 등 실제 센서 |
| 네트워크 | 안정적인 VPC 네트워크 | WiFi/LTE (간헐적 연결 가능) |
| TensorRT 엔진 | L40S용으로 빌드 | **Jetson Orin용으로 재빌드 필요** |

Greengrass는 간헐적 네트워크 연결을 지원하므로, 디바이스가 오프라인이 되어도 로컬에서 계속 동작하고, 연결이 복구되면 텔레메트리를 자동으로 전송합니다.
{% endhint %}
