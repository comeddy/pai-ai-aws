# 실습 4-2: Isaac ROS 배포 패키지 생성

TensorRT로 최적화한 모델을 Isaac ROS 기반 Docker 이미지로 패키징하고, Amazon ECR에 푸시합니다. 이 이미지가 실제 로봇(엣지 디바이스)에서 실행될 소프트웨어 스택입니다.

---

## Isaac ROS 아키텍처

Isaac ROS는 NVIDIA GPU에서 가속되는 ROS2 패키지 모음입니다. 로봇의 인지-판단-제어 파이프라인을 구성합니다.

| 패키지 | 역할 | 설명 |
|--------|------|------|
| **Visual SLAM** | 자기 위치 추정 | 카메라 이미지로부터 로봇의 현재 위치와 자세를 실시간 추정합니다. |
| **Object Detection** | 장애물 인식 | TensorRT 모델을 사용하여 카메라 이미지에서 장애물을 탐지합니다. |
| **Nav2** | 경로 계획 및 제어 | 목표 지점까지의 경로를 계획하고, 장애물을 회피하며 주행합니다. |

---

## ROS2 노드 그래프

로봇에서 실행되는 ROS2 노드들의 데이터 흐름입니다. 각 노드는 독립적인 프로세스로 실행되며, 토픽(topic)을 통해 메시지를 주고받습니다.

```
┌──────────┐     이미지      ┌──────────────┐     위치(/tf)
│  Camera  │───────────────→│  Visual SLAM │────────────────┐
│  (센서)  │                └──────────────┘                │
│          │     이미지      ┌──────────────────┐            │
│          │───────────────→│  Object Detection│            │
└──────────┘                │  (TensorRT)      │            │
                            └────────┬─────────┘            │
                          장애물(/obstacles)                 │
                                     │                      │
┌──────────┐     포인트클라우드       ▼                      ▼
│  LiDAR   │──────────────→┌──────────────────┐    ┌───────────────┐
│  (센서)  │               │  Nav2 Costmap    │───→│  Nav2 Planner │
└──────────┘               │  (장애물 지도)   │    │  (경로 계획)  │
                           └──────────────────┘    └───────┬───────┘
                                                           │
                                                           ▼
                                                   ┌───────────────┐
                                                   │ Nav2 Controller│
                                                   │ (주행 제어)    │
                                                   └───────┬───────┘
                                                           │
                                                    /cmd_vel (속도 명령)
                                                           │
                                                           ▼
                                                   ┌───────────────┐
                                                   │   모터 드라이버│
                                                   └───────────────┘
```

- **/tf**: 로봇의 위치와 자세 정보 (Transform)
- **/obstacles**: 탐지된 장애물의 위치와 종류
- **/cmd_vel**: 로봇에 전달되는 선속도(linear)와 각속도(angular) 명령

---

## Dockerfile 워크스루

`lab/sim2real/Dockerfile.isaac-ros`의 구조를 이해합니다.

```dockerfile
# 1단계: Isaac ROS 베이스 이미지
FROM nvcr.io/nvidia/isaac/ros:humble-3.0.1-aarch64
# Jetson용은 aarch64, x86 개발 시에는 x86_64 이미지를 사용합니다.

# 2단계: 워크스페이스 설정
ENV ROS_WS=/opt/ros_ws
WORKDIR ${ROS_WS}

# 3단계: ROS2 패키지 의존성 설치
COPY src/ ${ROS_WS}/src/
RUN apt-get update && \
    rosdep install --from-paths src --ignore-src -y && \
    rm -rf /var/lib/apt/lists/*

# 4단계: ROS2 패키지 빌드
RUN . /opt/ros/humble/setup.sh && \
    colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release

# 5단계: TensorRT 모델 복사
COPY output/tensorrt/*.engine ${ROS_WS}/models/

# 6단계: Launch 파일 및 설정 복사
COPY launch/ ${ROS_WS}/launch/
COPY config/ ${ROS_WS}/config/

# 7단계: 엔트리포인트
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["ros2", "launch", "launch/navigation.launch.py"]
```

| 단계 | 설명 |
|------|------|
| 1 | NVIDIA Isaac ROS 공식 베이스 이미지를 사용합니다. TensorRT, CUDA 등이 사전 설치되어 있습니다. |
| 2-3 | ROS2 워크스페이스를 구성하고 의존성을 설치합니다. |
| 4 | `colcon build`로 커스텀 ROS2 패키지를 빌드합니다. |
| 5 | 실습 4-1에서 생성한 TensorRT 엔진 파일을 복사합니다. |
| 6-7 | Launch 파일과 설정을 복사하고 엔트리포인트를 설정합니다. |

---

## Launch 파일 설명

`launch/navigation.launch.py`는 ROS2의 노드 실행을 정의하는 파일입니다.

```python
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        # Visual SLAM 노드
        Node(
            package='isaac_ros_visual_slam',
            executable='visual_slam_node',
            parameters=[{'enable_localization_n_mapping': True}],
        ),
        # Object Detection 노드 (TensorRT)
        Node(
            package='isaac_ros_detectnet',
            executable='detectnet_node',
            parameters=[{
                'engine_file_path': '/opt/ros_ws/models/perception_fp16.engine',
                'confidence_threshold': 0.5,
            }],
        ),
        # Nav2 Navigation 스택
        Node(
            package='nav2_bringup',
            executable='bringup_launch.py',
            parameters=['/opt/ros_ws/config/nav2_params.yaml'],
        ),
    ])
```

---

## Docker 이미지 빌드

```bash
cd lab/sim2real
docker build -f Dockerfile.isaac-ros -t pai-workshop/isaac-ros-nav:1.0.0 .
```

### 예상 출력

```
[+] Building 342.5s (14/14) FINISHED
 => [1/7] FROM nvcr.io/nvidia/isaac/ros:humble-3.0.1-aarch64
 => [2/7] WORKDIR /opt/ros_ws
 => [3/7] COPY src/ /opt/ros_ws/src/
 => [4/7] RUN apt-get update && rosdep install ...
 => [5/7] RUN . /opt/ros/humble/setup.sh && colcon build ...
 => [6/7] COPY output/tensorrt/*.engine /opt/ros_ws/models/
 => [7/7] COPY launch/ /opt/ros_ws/launch/
 => exporting to image
 => => naming to docker.io/pai-workshop/isaac-ros-nav:1.0.0

Total image size: 8.2 GB
```

{% hint style="warning" %}
**ECR 이미지 크기 및 빌드 시간 안내**

Isaac ROS 기반 Docker 이미지는 CUDA, TensorRT, ROS2 등을 포함하므로 **8~12GB** 정도의 크기를 가집니다. 빌드에는 약 **5~10분**이 소요됩니다.

ECR에 푸시할 때는 네트워크 속도에 따라 **10~20분**이 걸릴 수 있습니다. 워크샵에서는 사전 빌드된 이미지를 제공하므로 직접 빌드하지 않아도 됩니다.
{% endhint %}

---

## Amazon ECR에 푸시

빌드된 이미지를 Amazon ECR(Elastic Container Registry)에 업로드합니다.

### ECR 리포지토리 생성

```bash
aws ecr create-repository --repository-name pai-workshop/isaac-ros-nav
```

### ECR 로그인

```bash
aws ecr get-login-password --region ${AWS_REGION} | \
  docker login --username AWS --password-stdin \
  ${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com
```

### 이미지 태그 및 푸시

```bash
# 이미지 태그
docker tag pai-workshop/isaac-ros-nav:1.0.0 \
  ${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/pai-workshop/isaac-ros-nav:1.0.0

# ECR에 푸시
docker push \
  ${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/pai-workshop/isaac-ros-nav:1.0.0
```

### 예상 출력

```
The push refers to repository [123456789012.dkr.ecr.us-west-2.amazonaws.com/pai-workshop/isaac-ros-nav]
a1b2c3d4e5f6: Pushed
f6e5d4c3b2a1: Pushed
...
1.0.0: digest: sha256:abc123... size: 8234
```

---

## 푸시 결과 확인

```bash
aws ecr describe-images \
  --repository-name pai-workshop/isaac-ros-nav \
  --query 'imageDetails[*].{Tag:imageTags[0],Size:imageSizeInBytes,Pushed:imagePushedAt}' \
  --output table
```

```
------------------------------------------------------------
|                     DescribeImages                        |
+---------+-------------------+----------------------------+
|  Tag    |  Size             |  Pushed                    |
+---------+-------------------+----------------------------+
|  1.0.0  |  8234567890       |  2026-04-12T10:30:00+00:00 |
+---------+-------------------+----------------------------+
```

---

## 다음 단계

ECR에 업로드된 Docker 이미지를 AWS IoT Greengrass를 통해 엣지 디바이스에 배포합니다.
