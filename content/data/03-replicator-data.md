# 03. Isaac Replicator 센서 데이터 수집

Omniverse Replicator를 사용하여 Domain Randomization을 적용하고, 대규모 합성 센서 데이터를 수집합니다.

---

## Replicator 개념

### Omniverse Replicator란?

**Omniverse Replicator**는 NVIDIA에서 제공하는 대규모 합성 데이터 생성(Synthetic Data Generation, SDG) 프레임워크입니다. Isaac Sim 위에서 동작하며, 다음 세 가지 핵심 컴포넌트로 구성됩니다.

| 컴포넌트 | 역할 | 설명 |
|----------|------|------|
| **Randomizer** | 환경 변형 | 환경 파라미터를 프레임마다 자동으로 변경 |
| **Writer** | 데이터 저장 | 센서 데이터를 파일 시스템에 구조화된 형태로 저장 |
| **Annotator** | 라벨 생성 | 바운딩 박스, 세그멘테이션 마스크 등 어노테이션 자동 생성 |

### 동작 흐름

```
[환경 로드] → [Randomizer 적용] → [렌더링] → [Annotator] → [Writer] → [반복]
              (매 프레임 변형)     (센서 캡처)  (라벨 생성)   (파일 저장)
```

---

## Domain Randomization 항목

`lab/data/replicator_collect.py` 스크립트에서는 다음 항목에 Domain Randomization을 적용합니다.

### 조명 랜덤화

| 파라미터 | 범위 | 설명 |
|----------|------|------|
| 강도(Intensity) | 500 ~ 2000 lux | 어두운 환경부터 밝은 환경까지 |
| 색온도(Color Temperature) | 3000K ~ 6500K | 따뜻한 텅스텐 조명 ~ 차가운 주광색 |
| 위치(Position) | 천장 영역 내 랜덤 | 조명 방향에 따른 그림자 변화 |

조명 랜덤화는 실제 창고에서 경험할 수 있는 다양한 조명 조건을 시뮬레이션합니다. 모델이 특정 조명 조건에 의존하지 않도록 하는 것이 목적입니다.

### 장애물 위치 랜덤화

| 파라미터 | 범위 | 설명 |
|----------|------|------|
| 위치(X, Y) | 아레나 범위 내 | `scatter` 함수로 랜덤 배치 |
| 회전(Yaw) | 0° ~ 360° | 임의의 방향으로 회전 |
| 수량 | 10 ~ 30개 | 프레임마다 장애물 수 변경 |

`scatter` 함수는 객체들이 서로 겹치지 않도록 충돌 검사를 수행하면서 랜덤하게 배치합니다.

### 바닥 텍스처 랜덤화

| 텍스처 종류 | 설명 |
|------------|------|
| 콘크리트(Concrete) | 일반 창고 바닥 |
| 타일(Tile) | 정비된 창고 바닥 |
| 에폭시(Epoxy) | 코팅된 공장 바닥 |
| 아스팔트(Asphalt) | 외부 또는 오래된 바닥 |

매 프레임마다 위 텍스처 중 하나가 랜덤하게 선택되어 적용됩니다.

---

## 실행

Isaac Sim 컨테이너 내부에서 아래 명령어를 실행합니다.

```bash
./isaac-sim.sh --exec lab/data/replicator_collect.py --num-frames 5000 --headless
```

### CLI 옵션

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `--num-frames` | `5000` | 수집할 총 프레임 수 |
| `--headless` | (비활성) | GUI 없이 실행 |
| `--output-dir` | `output/dataset` | 출력 디렉토리 |
| `--resolution` | `640x480` | 이미지 해상도 |

{% hint style="info" %}
5000 프레임 수집에는 약 **20-30분**이 소요됩니다. `--headless` 모드를 사용하면 렌더링 오버헤드가 줄어 더 빠르게 수집할 수 있습니다.
{% endhint %}

---

## 출력 디렉토리 구조

수집이 완료되면 다음과 같은 디렉토리 구조가 생성됩니다.

```
output/dataset/
├── rgb/                    # RGB 컬러 이미지
│   ├── frame_000000.png
│   ├── frame_000001.png
│   └── ...
├── lidar/                  # LiDAR 포인트 클라우드
│   ├── frame_000000.npy
│   ├── frame_000001.npy
│   └── ...
├── depth/                  # Depth 깊이 이미지
│   ├── frame_000000.npy
│   ├── frame_000001.npy
│   └── ...
├── bbox/                   # 2D 바운딩 박스 어노테이션
│   ├── frame_000000.json
│   ├── frame_000001.json
│   └── ...
├── odometry/               # 로봇 위치/속도 정보
│   ├── frame_000000.json
│   ├── frame_000001.json
│   └── ...
└── metadata.json           # 수집 메타데이터
```

### 디렉토리별 상세 설명

| 디렉토리 | 파일 형식 | 내용 |
|----------|----------|------|
| `rgb/` | PNG (640x480) | 로봇 카메라 시점의 컬러 이미지 |
| `lidar/` | NumPy (.npy) | 3D 포인트 클라우드 (N x 4: x, y, z, intensity) |
| `depth/` | NumPy (.npy) | 깊이 맵 (640x480, float32, 단위: 미터) |
| `bbox/` | JSON | 객체별 2D 바운딩 박스 좌표 및 클래스 라벨 |
| `odometry/` | JSON | 로봇 위치(x, y, z), 방향(quaternion), 선속도, 각속도 |

---

## 수집된 데이터 샘플 확인

### RGB 이미지 확인

```bash
# 이미지 파일 수 확인
ls output/dataset/rgb/ | wc -l

# 첫 번째 이미지 확인 (DCV 환경에서)
eog output/dataset/rgb/frame_000000.png
```

### 바운딩 박스 어노테이션 확인

```bash
cat output/dataset/bbox/frame_000000.json | python -m json.tool
```

출력 예시:

```json
{
  "frame_id": 0,
  "annotations": [
    {
      "class": "shelf",
      "bbox": [120, 80, 340, 290],
      "confidence": 1.0
    },
    {
      "class": "box",
      "bbox": [400, 150, 510, 230],
      "confidence": 1.0
    }
  ]
}
```

### LiDAR 포인트 클라우드 확인

```bash
python -c "
import numpy as np
pc = np.load('output/dataset/lidar/frame_000000.npy')
print(f'Shape: {pc.shape}')
print(f'X range: [{pc[:,0].min():.2f}, {pc[:,0].max():.2f}]')
print(f'Y range: [{pc[:,1].min():.2f}, {pc[:,1].max():.2f}]')
print(f'Z range: [{pc[:,2].min():.2f}, {pc[:,2].max():.2f}]')
"
```

{% hint style="info" %}
**프레임 수와 데이터 다양성의 관계**: 프레임 수가 많을수록 더 다양한 환경 조건이 포함됩니다. 그러나 무작정 늘리는 것보다 Domain Randomization 범위를 넓히는 것이 더 효과적입니다. 일반적으로 5,000~10,000 프레임이면 기본적인 모델 학습에 충분하며, 프로덕션 수준에서는 50,000 프레임 이상을 권장합니다.
{% endhint %}

---

## 다음 단계

센서 데이터 수집이 완료되었습니다. [04. 데이터 전처리 및 S3 업로드](04-preprocessing-s3.md)로 진행하여 데이터를 검증하고 클라우드에 업로드합니다.
