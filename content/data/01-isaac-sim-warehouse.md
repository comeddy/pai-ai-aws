# 01. Isaac Sim 창고 환경 구성

Isaac Sim에서 창고(warehouse) 환경을 구성하고, Nova Carter 로봇에 다양한 센서를 장착합니다.

---

## 사전 확인

- EC2 GPU 인스턴스(g5.2xlarge)에 SSH 또는 DCV로 접속되어 있는지 확인합니다.
- Isaac Sim 컨테이너가 Pull 되어 있는지 확인합니다.

---

## Isaac Sim 컨테이너 실행

Isaac Sim은 Docker 컨테이너로 실행합니다. 아래 명령어로 컨테이너를 시작합니다.

```bash
docker run --rm -it \
  --gpus all \
  --network host \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v $(pwd)/lab:/workspace/lab \
  -v $(pwd)/output:/workspace/output \
  nvcr.io/nvidia/isaac-sim:2023.1.1 \
  bash
```

| 옵션 | 설명 |
|------|------|
| `--gpus all` | 호스트의 모든 GPU를 컨테이너에 할당 |
| `--network host` | 호스트 네트워크를 사용 (DCV 연동) |
| `-v $(pwd)/lab:/workspace/lab` | 워크샵 실습 코드를 컨테이너에 마운트 |
| `-v $(pwd)/output:/workspace/output` | 출력 디렉토리 마운트 |

---

## 스크립트 구조 이해

`lab/data/warehouse_scene.py` 스크립트는 다음과 같은 단계로 창고 환경을 구성합니다.

### 1. Warehouse USD 에셋 로드

Isaac Sim은 **USD(Universal Scene Description)** 포맷을 사용하여 3D 장면을 기술합니다. 먼저 NVIDIA에서 제공하는 창고 환경 에셋을 로드합니다.

```python
WAREHOUSE_USD = (
    "omniverse://localhost/NVIDIA/Assets/Isaac/Environments/"
    "Warehouse/full_warehouse.usd"
)

# 스테이지에 창고 환경 추가
stage_utils.add_reference_to_stage(
    usd_path=WAREHOUSE_USD,
    prim_path="/World/Warehouse",
)
```

이 코드는 Omniverse Nucleus 서버에서 창고 USD 에셋을 가져와 `/World/Warehouse` 경로에 배치합니다. 창고에는 바닥, 벽, 기본 구조물이 포함되어 있습니다.

### 2. 장애물 배치 로직

학습 데이터의 다양성을 위해 장애물을 랜덤하게 배치합니다.

```python
OBSTACLE_ASSETS = {
    "shelf":   ".../Warehouse/Props/Shelf.usd",
    "box":     ".../Warehouse/Props/Box.usd",
    "pallet":  ".../Warehouse/Props/Pallet.usd",
}

def _place_obstacles(num_obstacles, seed, *, x_range, y_range):
    rng = np.random.default_rng(seed=seed)
    obstacle_keys = list(OBSTACLE_ASSETS.keys())
    placements = []
    for i in range(num_obstacles):
        obs_type = str(rng.choice(obstacle_keys))
        x = float(rng.uniform(*x_range))
        y = float(rng.uniform(*y_range))
        yaw = float(rng.uniform(0.0, 360.0))
        placements.append({
            "prim_path": f"/World/Obstacles/{obs_type}_{i}",
            "usd_path": OBSTACLE_ASSETS[obs_type],
            "translation": (x, y, 0.0),
            "orientation": _euler_z_to_quaternion(yaw),
        })
    return placements
```

- **장애물 종류**: 선반(shelf), 박스(box), 팔레트(pallet) 3종
- **배치 범위**: X축 -10m ~ +10m, Y축 -10m ~ +10m
- **랜덤 요소**: 종류, 위치(x, y), 회전(yaw)이 모두 랜덤
- **시드(seed)**: 동일 시드를 사용하면 동일한 배치를 재현할 수 있음

### 3. Nova Carter 로봇 추가

NVIDIA의 자율주행 로봇 플랫폼인 **Nova Carter**를 장면에 추가합니다.

```python
NOVA_CARTER_USD = (
    "omniverse://localhost/NVIDIA/Assets/Isaac/Robots/Carter/nova_carter.usd"
)

stage_utils.add_reference_to_stage(
    usd_path=NOVA_CARTER_USD,
    prim_path="/World/Robot",
)
```

Nova Carter는 차동 구동(differential drive) 방식의 모바일 로봇으로, 실내 자율주행에 최적화되어 있습니다.

### 4. 센서 구성

로봇에 4종의 센서를 장착합니다.

| 센서 | 클래스 | 용도 |
|------|--------|------|
| **LiDAR** | `LidarRtx` | 360도 3D 포인트 클라우드 수집 |
| **RGB 카메라** | `Camera` | 컬러 이미지 캡처 (640x480, 30Hz) |
| **Depth 카메라** | `Camera` | 깊이 정보 캡처 (640x480, 30Hz) |
| **IMU** | `IMUSensor` | 가속도 및 각속도 측정 |

```python
_lidar = LidarRtx(
    prim_path="/World/Robot/Sensors/Lidar",
    name="lidar",
)

_rgb_camera = Camera(
    prim_path="/World/Robot/Sensors/RGBCamera",
    resolution=(640, 480),
    frequency=30,
)

_depth_camera = Camera(
    prim_path="/World/Robot/Sensors/DepthCamera",
    resolution=(640, 480),
    frequency=30,
)

_imu = IMUSensor(
    prim_path="/World/Robot/Sensors/IMU",
    name="imu",
)
```

---

## 실행

Isaac Sim 컨테이너 내부에서 아래 명령어를 실행합니다.

```bash
./isaac-sim.sh --exec lab/data/warehouse_scene.py
```

### CLI 옵션

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `--headless` | (비활성) | GUI 없이 실행 (클라우드 환경에서 유용) |
| `--num-obstacles` | `15` | 배치할 장애물 수 |
| `--seed` | `42` | 랜덤 시드 (재현성 보장) |
| `--output` | `output/warehouse_scene.usd` | 내보낸 USD 파일 경로 |

예시 — 장애물 30개로 실행:

```bash
./isaac-sim.sh --exec lab/data/warehouse_scene.py --num-obstacles 30 --seed 7
```

---

## DCV를 통한 UI 확인

GUI 모드로 실행한 경우, NICE DCV 원격 데스크톱에서 Isaac Sim의 3D 뷰포트를 확인할 수 있습니다.

1. DCV 클라이언트로 EC2 인스턴스에 접속합니다.
2. Isaac Sim 뷰포트에서 창고 환경, 장애물 배치, 로봇 위치를 시각적으로 확인합니다.
3. 마우스로 카메라를 조작하여 장면을 다양한 각도에서 살펴봅니다.

---

## 직접 해보기

스크립트의 파라미터를 변경하여 다양한 환경을 구성해 보세요.

1. **장애물 수 변경**: `--num-obstacles 5`부터 `--num-obstacles 50`까지 변경하면서 밀도 차이를 관찰합니다.
2. **시드 변경**: `--seed` 값을 바꾸면 완전히 다른 배치를 얻을 수 있습니다.
3. **코드 수정**: `warehouse_scene.py`에서 `OBSTACLE_ASSETS`에 새로운 에셋(예: `forklift`, `cone`)을 추가해 봅니다.

{% hint style="info" %}
**USD(Universal Scene Description)** 는 Pixar가 개발한 3D 장면 기술 포맷으로, NVIDIA Omniverse 생태계의 핵심 파일 포맷입니다. USD 파일은 계층적 구조로 3D 객체, 재질, 조명, 물리 속성 등을 정의하며, 여러 응용 프로그램 간에 3D 데이터를 교환하는 데 사용됩니다.
{% endhint %}

---

## 다음 단계

창고 환경이 구성되었습니다. [02. Cosmos 시나리오 다양화](02-cosmos-scenario.md)로 진행하여 AI 기반으로 환경 변형을 생성합니다.
