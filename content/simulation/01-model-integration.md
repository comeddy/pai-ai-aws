# 실습 3-1: Isaac Sim에 학습된 모델 통합

학습이 완료된 Perception 모델과 Navigation 정책을 Isaac Sim의 OmniGraph 파이프라인에 통합하여, 시뮬레이션 환경에서 로봇이 자율 주행하도록 구성합니다.

---

## EC2 인스턴스 업그레이드

Isaac Sim의 물리 기반 렌더링과 모델 추론을 동시에 수행하려면 기존 g5.2xlarge에서 g6e.4xlarge로 업그레이드해야 합니다.

### 방법 1: CloudFormation 스택 업데이트

1. AWS 콘솔에서 **CloudFormation** 서비스로 이동합니다.
2. 워크샵 스택을 선택하고 **Update** 버튼을 클릭합니다.
3. **Use current template**을 선택합니다.
4. `InstanceType` 파라미터를 `g6e.4xlarge`로 변경합니다.
5. 나머지 설정은 그대로 두고 스택 업데이트를 실행합니다.

### 방법 2: 새 스택 배포

기존 스택을 유지하면서 새로운 스택을 배포할 수도 있습니다.

```bash
aws cloudformation create-stack \
  --stack-name pai-workshop-sim \
  --template-body file://infra/ec2-template.yaml \
  --parameters ParameterKey=InstanceType,ParameterValue=g6e.4xlarge \
  --capabilities CAPABILITY_IAM
```

### DCV 재접속

인스턴스 업그레이드 후 새로운 Public IP가 할당됩니다. CloudFormation Outputs에서 새 IP를 확인하고 DCV 클라이언트로 재접속하세요.

```bash
# 새 인스턴스 IP 확인
aws cloudformation describe-stacks \
  --stack-name pai-workshop-sim \
  --query 'Stacks[0].Outputs[?OutputKey==`PublicIP`].OutputValue' \
  --output text
```

{% hint style="warning" %}
인스턴스 업그레이드에는 약 5-10분이 소요됩니다. 스택 상태가 `UPDATE_COMPLETE`가 될 때까지 기다려주세요.
{% endhint %}

---

## OmniGraph 파이프라인 개념도

학습된 두 모델이 로봇의 센서와 제어기 사이에서 어떻게 연결되는지 확인합니다.

```
┌─────────────────────────────────────────────────────────────────────┐
│                      OmniGraph Pipeline                             │
│                                                                     │
│  [LiDAR Sensor] ──→ [Navigation Policy] ──→ [Diff Controller] ──→ [Motors]
│  [RGB Camera]   ──→ [Perception Model]  ──→ [Obstacle Info]   ──↗  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

각 노드의 역할은 다음과 같습니다.

| 노드 | 역할 | 입력 | 출력 |
|------|------|------|------|
| **LiDAR Sensor** | 360도 거리 측정 데이터 수집 | 시뮬레이션 물리 환경 | 1D 거리 배열 |
| **RGB Camera** | 전방 카메라 이미지 캡처 | 시뮬레이션 렌더링 | RGB 이미지 텐서 |
| **Perception Model** | 장애물 탐지 및 분류 | RGB 이미지 | 바운딩 박스 + 클래스 |
| **Navigation Policy** | 경로 계획 및 회피 행동 결정 | LiDAR + 장애물 정보 + 목표 위치 | 선속도, 각속도 |
| **Diff Controller** | 속도 명령을 모터 토크로 변환 | 선속도, 각속도 | 좌/우 모터 토크 |
| **Motors** | 바퀴 구동 | 모터 토크 | 물리 시뮬레이션 반영 |

---

## 코드 워크스루: `lab/simulation/integrate_models.py`

이 스크립트는 OmniGraph 파이프라인을 프로그래밍 방식으로 생성합니다.

### 1. OmniGraph 생성

```python
import omni.graph.core as og

# OmniGraph 컨트롤러 생성
graph_path = "/World/RobotGraph"
og.Controller.edit(
    {"graph_path": graph_path, "evaluator_name": "push"},
    {
        og.Controller.Keys.CREATE_NODES: [
            ("lidar_reader", "omni.isaac.sensor.IsaacReadLidar"),
            ("camera_reader", "omni.isaac.sensor.IsaacReadCamera"),
            ("perception", "omni.isaac.ml.OnnxInference"),
            ("navigation", "omni.isaac.ml.OnnxInference"),
            ("diff_controller", "omni.isaac.wheeled_robots.DifferentialController"),
        ],
        # ... 노드 연결 설정
    }
)
```

- `evaluator_name: "push"`: 데이터가 생성되면 즉시 다음 노드로 전달하는 push 방식을 사용합니다.

### 2. 모델 파일 로드

```python
# Perception 모델 (ONNX 형식) 로드
perception_node.set_attribute("model_path", "output/models/perception.onnx")

# Navigation 정책 (ONNX 형식) 로드
navigation_node.set_attribute("model_path", "output/models/navigation.onnx")
```

### 3. 데이터 흐름 연결

```python
# LiDAR → Navigation Policy
og.Controller.connect(f"{graph_path}/lidar_reader.outputs:data",
                      f"{graph_path}/navigation.inputs:observations")

# Camera → Perception Model
og.Controller.connect(f"{graph_path}/camera_reader.outputs:image",
                      f"{graph_path}/perception.inputs:image")

# Perception → Navigation (장애물 정보 전달)
og.Controller.connect(f"{graph_path}/perception.outputs:detections",
                      f"{graph_path}/navigation.inputs:obstacles")

# Navigation → Diff Controller (속도 명령 전달)
og.Controller.connect(f"{graph_path}/navigation.outputs:action",
                      f"{graph_path}/diff_controller.inputs:velocity_command")
```

---

## 실행

DCV 데스크톱 세션에서 다음 명령을 실행합니다.

```bash
./isaac-sim.sh --exec lab/simulation/integrate_models.py \
  --perception-model output/models/perception.onnx \
  --navigation-policy output/models/navigation.onnx \
  --goal-x 5.0 --goal-y 3.0
```

| 파라미터 | 설명 | 기본값 |
|---------|------|--------|
| `--perception-model` | Perception ONNX 모델 경로 | `output/models/perception.onnx` |
| `--navigation-policy` | Navigation ONNX 정책 경로 | `output/models/navigation.onnx` |
| `--goal-x` | 목표 지점 X 좌표 (미터) | `5.0` |
| `--goal-y` | 목표 지점 Y 좌표 (미터) | `3.0` |

{% hint style="info" %}
Isaac Sim 초기 로딩에 1-2분이 소요될 수 있습니다. "Ready" 메시지가 출력될 때까지 기다려주세요.
{% endhint %}

---

## DCV에서 로봇 주행 관찰

실행이 시작되면 DCV 화면에서 다음을 확인할 수 있습니다.

1. **창고 환경**: 선반, 팔레트, 통로가 배치된 시뮬레이션 창고
2. **로봇 움직임**: 로봇이 LiDAR와 카메라 데이터를 기반으로 목표 지점까지 이동
3. **센서 시각화**: LiDAR 빔과 카메라 시야각이 실시간으로 표시
4. **경로 표시**: 로봇이 지나온 경로가 파란색 선으로 표시

---

## 파이프라인 디버깅 팁

문제가 발생했을 때 확인할 사항들입니다.

### 로봇이 움직이지 않는 경우

```bash
# OmniGraph 노드 상태 확인
# Isaac Sim Python 콘솔에서:
import omni.graph.core as og
graph = og.get_graph_by_path("/World/RobotGraph")
print(graph.get_node_count())  # 노드 수 확인
```

### 모델 추론 오류 발생 시

- ONNX 모델 파일 경로가 올바른지 확인합니다.
- 모델 입력 텐서 shape이 센서 데이터와 일치하는지 확인합니다.
- GPU 메모리가 충분한지 `nvidia-smi`로 확인합니다.

### 로봇이 장애물에 충돌하는 경우

- Perception 모델의 탐지 결과가 Navigation 정책에 정상적으로 전달되는지 확인합니다.
- OmniGraph의 연결(Connection)이 빠진 부분이 없는지 점검합니다.

{% hint style="success" %}
로봇이 목표 지점에 도달하면 "Goal Reached!" 메시지가 출력됩니다. 다음 실습으로 넘어가세요.
{% endhint %}
