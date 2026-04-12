# Checkpoint: Stage 1 데이터셋

이 페이지에서는 Stage 1(합성 데이터 생성)을 건너뛰고 사전 제공된 데이터셋을 사용하는 방법을 안내합니다.

---

## 언제 사용하나요?

다음 상황에서 이 Checkpoint를 활용합니다.

- Stage 1 실습을 건너뛰고 바로 **Stage 2: Training**으로 진행하고 싶은 경우
- Isaac Sim 또는 Replicator 실행 중 문제가 발생한 경우
- 시간이 제한되어 데이터 생성 단계를 생략해야 하는 경우

---

## 데이터셋 복사

아래 명령어를 실행하여 사전 제공된 데이터셋을 자신의 S3 버킷에 복사합니다.

```bash
aws s3 cp s3://pai-workshop-public/checkpoints/stage1/ \
  s3://$PAI_S3_BUCKET/workshop-data/ \
  --recursive
```

복사 완료까지 약 **3-5분** 소요됩니다.

---

## 데이터셋 구조

복사된 데이터셋은 Stage 1 실습을 완료했을 때와 동일한 구조를 가집니다.

```
s3://<bucket>/workshop-data/
├── train/                  # 학습 세트 (3,500 프레임)
│   ├── rgb/               # RGB 컬러 이미지 (PNG, 640x480)
│   ├── lidar/             # LiDAR 포인트 클라우드 (NumPy)
│   ├── depth/             # Depth 깊이 이미지 (NumPy)
│   ├── bbox/              # 2D 바운딩 박스 어노테이션 (JSON)
│   └── odometry/          # 로봇 위치/속도 정보 (JSON)
├── val/                    # 검증 세트 (750 프레임)
│   ├── rgb/
│   ├── lidar/
│   ├── depth/
│   ├── bbox/
│   └── odometry/
├── test/                   # 테스트 세트 (750 프레임)
│   ├── rgb/
│   ├── lidar/
│   ├── depth/
│   ├── bbox/
│   └── odometry/
├── manifest.json           # 데이터셋 메타데이터
└── statistics.json         # 클래스 분포 통계
```

## 파일 수 및 용량

| 항목 | 값 |
|------|-----|
| 총 프레임 수 | 5,000 |
| Train / Val / Test | 3,500 / 750 / 750 |
| 센서 모달리티 | RGB, LiDAR, Depth, BBox, Odometry |
| 객체 클래스 | shelf, box, pallet, person, forklift |
| 이미지 해상도 | 640 x 480 |
| 총 용량 | 약 8.5 GB |

---

## 복사 확인

데이터셋이 정상적으로 복사되었는지 확인합니다.

```bash
aws s3 ls s3://$PAI_S3_BUCKET/workshop-data/ --recursive --summarize
```

예상 출력:

```
...
Total Objects: 25000
   Total Size: 8.5 GiB
```

매니페스트 파일을 확인하여 데이터셋 메타데이터를 검증합니다.

```bash
aws s3 cp s3://$PAI_S3_BUCKET/workshop-data/manifest.json - | python -m json.tool
```

---

## 다음 단계

데이터셋이 준비되었습니다. [Stage 2: Training](../training/README.md)으로 진행하여 모델 학습을 시작합니다.
