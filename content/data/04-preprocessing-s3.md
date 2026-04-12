# 04. 데이터 전처리 및 S3 업로드

수집된 합성 데이터를 검증, 전처리하고 S3 버킷에 업로드하여 학습 파이프라인에서 사용할 수 있도록 준비합니다.

---

## 스크립트 실행

EC2 인스턴스에서 아래 명령어를 실행합니다. (Isaac Sim 컨테이너 외부에서 실행)

```bash
python lab/data/preprocess_upload.py \
  --data-dir output/dataset \
  --bucket $PAI_S3_BUCKET
```

### 주요 파라미터

| 파라미터 | 설명 |
|----------|------|
| `--data-dir` | Replicator가 생성한 데이터 디렉토리 경로 |
| `--bucket` | 업로드할 S3 버킷 이름 (환경 변수 `$PAI_S3_BUCKET` 사용) |
| `--prefix` | S3 내 저장 경로 (기본값: `workshop-data/`) |
| `--split-ratio` | Train/Val/Test 분할 비율 (기본값: `0.7,0.15,0.15`) |

---

## 데이터 검증

스크립트는 업로드 전에 자동으로 데이터 검증을 수행합니다.

### 검증 결과 해석

실행하면 다음과 같은 검증 리포트가 출력됩니다.

```
========== Data Validation Report ==========

[1/4] File count check
  RGB frames:      5000 ✓
  LiDAR frames:    5000 ✓
  Depth frames:    5000 ✓
  BBox annotations: 5000 ✓
  Odometry files:  5000 ✓
  Status: PASS — all modalities have matching frame counts

[2/4] Image resolution check
  Expected: 640 x 480
  Checked: 5000 / 5000 frames
  Mismatched: 0
  Status: PASS

[3/4] NaN value check
  Depth maps with NaN: 0 / 5000
  LiDAR clouds with NaN: 0 / 5000
  Status: PASS

[4/4] Annotation integrity check
  Empty annotations: 12 / 5000 (0.24%)
  Status: PASS (threshold: < 5%)

============================================
Overall: ALL CHECKS PASSED
============================================
```

| 검증 항목 | 설명 | 주의 사항 |
|----------|------|----------|
| **파일 수 일치** | 모든 센서 모달리티의 프레임 수가 동일한지 확인 | 불일치 시 해당 프레임을 제거하거나 재수집 필요 |
| **이미지 해상도** | 모든 RGB/Depth 이미지가 설정된 해상도인지 확인 | 해상도 불일치는 학습 시 오류 발생 원인 |
| **NaN 값** | Depth 맵과 LiDAR에 NaN(Not a Number)이 포함되어 있는지 확인 | NaN 값은 학습 불안정을 유발 |
| **어노테이션 무결성** | 빈 어노테이션(객체가 없는 프레임)의 비율 확인 | 소량은 정상 (로봇이 빈 공간을 바라보는 프레임) |

---

## 통계 시각화

스크립트는 데이터셋의 통계를 출력합니다.

### 클래스 분포

```
========== Class Distribution ==========

Class        Count     Ratio
─────────────────────────────────────
shelf        12,340    32.1%  ████████████████
box           9,870    25.7%  █████████████
pallet        7,650    19.9%  ██████████
person        5,120    13.3%  ███████
forklift      3,450     9.0%  █████
─────────────────────────────────────
Total        38,430   100.0%

=========================================
```

### 클래스 밸런스가 중요한 이유

객체 인식 모델의 학습에서 **클래스 밸런스**는 성능에 큰 영향을 미칩니다.

| 상황 | 문제 | 해결 방법 |
|------|------|----------|
| 특정 클래스가 너무 많음 | 모델이 해당 클래스에 편향 | 언더샘플링 또는 가중치 조정 |
| 특정 클래스가 너무 적음 | 해당 클래스의 인식 성능 저하 | 오버샘플링 또는 추가 데이터 생성 |
| 비교적 균형 잡힘 | 이상적 | 그대로 사용 |

위 결과에서 `shelf`와 `forklift`의 비율 차이가 있지만, 창고 환경의 실제 분포를 반영한 것이므로 그대로 사용합니다.

---

## Train/Val/Test 분할

데이터셋은 학습(Train), 검증(Validation), 테스트(Test) 세트로 분할됩니다.

| 세트 | 비율 | 프레임 수 (5000 기준) | 용도 |
|------|------|---------------------|------|
| **Train** | 70% | 3,500 | 모델 학습에 사용 |
| **Validation** | 15% | 750 | 학습 중 과적합 모니터링 |
| **Test** | 15% | 750 | 최종 모델 성능 평가 |

분할은 랜덤으로 수행되며, 프레임 단위로 나뉩니다. 동일한 시드를 사용하여 재현 가능합니다.

---

## S3 업로드 및 확인

검증과 분할이 완료되면 자동으로 S3에 업로드됩니다.

### 업로드 구조

```
s3://<bucket>/workshop-data/
├── train/
│   ├── rgb/
│   ├── lidar/
│   ├── depth/
│   ├── bbox/
│   └── odometry/
├── val/
│   ├── rgb/
│   ├── lidar/
│   ├── depth/
│   ├── bbox/
│   └── odometry/
├── test/
│   ├── rgb/
│   ├── lidar/
│   ├── depth/
│   ├── bbox/
│   └── odometry/
├── manifest.json
└── statistics.json
```

### AWS 콘솔에서 확인

1. [AWS Management Console](https://console.aws.amazon.com/)에 로그인합니다.
2. **S3** 서비스로 이동합니다.
3. 워크샵 버킷(`$PAI_S3_BUCKET`)을 클릭합니다.
4. `workshop-data/` 폴더에서 업로드된 데이터를 확인합니다.

### CLI로 확인

```bash
aws s3 ls s3://$PAI_S3_BUCKET/workshop-data/ --recursive --summarize
```

출력 예시:

```
...
2026-04-12 10:30:00     307200 workshop-data/train/rgb/frame_000000.png
2026-04-12 10:30:00     307200 workshop-data/train/rgb/frame_000001.png
...

Total Objects: 25000
   Total Size: 8.5 GiB
```

---

## 매니페스트 JSON 구조

`manifest.json` 파일은 데이터셋의 전체 구조와 메타데이터를 기술합니다.

```json
{
  "version": "1.0",
  "created_at": "2026-04-12T10:30:00Z",
  "source": "isaac-sim-replicator",
  "total_frames": 5000,
  "splits": {
    "train": {
      "frames": 3500,
      "path": "train/"
    },
    "val": {
      "frames": 750,
      "path": "val/"
    },
    "test": {
      "frames": 750,
      "path": "test/"
    }
  },
  "modalities": ["rgb", "lidar", "depth", "bbox", "odometry"],
  "image_resolution": [640, 480],
  "classes": ["shelf", "box", "pallet", "person", "forklift"],
  "statistics": {
    "total_annotations": 38430,
    "class_distribution": {
      "shelf": 12340,
      "box": 9870,
      "pallet": 7650,
      "person": 5120,
      "forklift": 3450
    }
  }
}
```

이 매니페스트 파일은 다음 단계(Stage 2: Training)에서 SageMaker Training Job이 데이터셋을 로드할 때 참조합니다.

---

## 다음 단계

데이터셋이 S3에 업로드되었습니다. [Stage 2: Training](../training/README.md)으로 진행하여 모델 학습을 시작합니다.

{% hint style="info" %}
이 단계를 건너뛰었거나 문제가 발생한 경우, [Checkpoint](checkpoint.md)에서 사전 제공 데이터셋을 복사하여 다음 단계를 진행할 수 있습니다.
{% endhint %}
