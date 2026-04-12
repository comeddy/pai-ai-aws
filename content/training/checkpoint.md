# Checkpoint: Stage 2 학습된 모델

이 페이지에서는 Stage 2(모델 학습)를 건너뛰고 사전 학습된 모델을 사용하는 방법을 안내합니다.

---

## 언제 사용하나요?

다음 상황에서 이 Checkpoint를 활용합니다.

- Stage 2 실습을 건너뛰고 바로 **Stage 3: Simulation**으로 진행하고 싶은 경우
- SageMaker Training Job 실행 중 문제가 발생한 경우
- Isaac Lab 환경에서 학습이 정상적으로 완료되지 않은 경우
- 시간이 제한되어 학습 단계를 생략해야 하는 경우

---

## 사전 학습된 모델 다운로드

아래 명령어를 실행하여 사전 학습된 모델 파일을 로컬에 다운로드합니다.

```bash
# Perception 모델 (ONNX 포맷)
aws s3 cp s3://pai-workshop-public/checkpoints/stage2/perception_model.onnx \
  output/models/perception_model.onnx

# Navigation 정책 (PyTorch checkpoint)
aws s3 cp s3://pai-workshop-public/checkpoints/stage2/navigation_policy.pt \
  output/models/navigation_policy.pt
```

다운로드 완료까지 약 **1-2분** 소요됩니다.

---

## 모델 파일 설명

### Perception 모델

| 항목 | 값 |
|------|-----|
| 파일명 | `perception_model.onnx` |
| 포맷 | ONNX (Open Neural Network Exchange) |
| 파일 크기 | 약 95 MB |
| 백본 | ResNet-50 (ImageNet 사전학습) |
| 입력 | RGB 이미지 (640 x 480 x 3) |
| 출력 | 바운딩 박스 + 클래스 + confidence score |
| 클래스 | shelf, box, pallet, person, forklift (5종) |
| mAP@0.5 | 0.82 |
| mAP@0.5:0.95 | 0.58 |

### Navigation 정책

| 항목 | 값 |
|------|-----|
| 파일명 | `navigation_policy.pt` |
| 포맷 | PyTorch checkpoint |
| 파일 크기 | 약 15 MB |
| 알고리즘 | PPO (Proximal Policy Optimization) |
| 입력 | 260차원 관측 벡터 (LiDAR 256 + goal 2 + velocity 2) |
| 출력 | 2차원 행동 벡터 (선속도, 각속도) |
| 네트워크 | MLP [260, 256, 128, 64, 2] |
| 성공률 | 85.2% |
| 충돌률 | 6.8% |
| 학습 환경 수 | 512 병렬 환경 |
| 학습 반복 횟수 | 1,000 iterations |

---

## 다운로드 확인

모델 파일이 정상적으로 다운로드되었는지 확인합니다.

```bash
ls -lh output/models/
```

예상 출력:

```
-rw-r--r-- 1 user user  95M Apr 12 12:00 perception_model.onnx
-rw-r--r-- 1 user user  15M Apr 12 12:00 navigation_policy.pt
```

모델 파일의 무결성을 간단히 검증합니다.

```bash
# Python에서 모델 로드 확인
python -c "
import onnxruntime as ort
session = ort.InferenceSession('output/models/perception_model.onnx')
print('Perception 모델 로드 성공')
print(f'  입력: {session.get_inputs()[0].shape}')
print(f'  출력: {[o.name for o in session.get_outputs()]}')
"

python -c "
import torch
checkpoint = torch.load('output/models/navigation_policy.pt', map_location='cpu')
print('Navigation 정책 로드 성공')
print(f'  학습 반복: {checkpoint.get(\"iteration\", \"N/A\")}')
print(f'  평균 보상: {checkpoint.get(\"mean_reward\", \"N/A\")}')
"
```

---

## S3에 업로드 (선택 사항)

후속 단계에서 S3 경로를 참조하는 경우, 모델을 자신의 S3 버킷에도 업로드합니다.

```bash
aws s3 cp output/models/perception_model.onnx \
  s3://$PAI_S3_BUCKET/models/perception/v1/perception_model.onnx

aws s3 cp output/models/navigation_policy.pt \
  s3://$PAI_S3_BUCKET/models/navigation/v1/navigation_policy.pt
```

---

## 다음 단계

모델이 준비되었습니다. [Stage 3: Simulation](../simulation/README.md)으로 진행하여 학습된 모델을 시뮬레이션 환경에서 통합 테스트합니다.
