# 실습 4-1: TensorRT로 모델 최적화

Stage 3에서 검증한 ONNX 모델을 NVIDIA TensorRT로 변환하여, 엣지 디바이스에서 실시간 추론이 가능하도록 최적화합니다.

---

## TensorRT 개념

TensorRT는 NVIDIA GPU에 최적화된 추론 엔진입니다. 학습된 모델을 배포 환경에 맞게 자동으로 최적화합니다.

### 핵심 최적화 기법

```
원본 모델 (ONNX)                    TensorRT 엔진
┌────────────────────┐            ┌────────────────────┐
│  Conv → BN → ReLU  │            │  CBR 융합 커널     │  ← 레이어 융합
│  Conv → BN → ReLU  │   ────→   │  CBR 융합 커널     │
│  FC → Softmax      │            │  FC+Softmax 융합   │
│  (FP32, 12ms)      │            │  (FP16, 1.8ms)     │  ← 양자화
└────────────────────┘            └────────────────────┘
```

| 최적화 기법 | 설명 |
|------------|------|
| **그래프 최적화** | 연속된 레이어(Conv+BN+ReLU)를 하나의 융합 커널로 합쳐 메모리 접근과 커널 호출을 줄입니다. |
| **커널 자동 튜닝** | 대상 GPU에 가장 적합한 CUDA 커널을 자동으로 선택하고 튜닝합니다. |
| **FP16 양자화** | FP32 가중치를 FP16으로 변환합니다. 정밀도 감소가 거의 없으면서 속도가 약 2배 향상됩니다. |
| **INT8 양자화** | 캘리브레이션 데이터셋을 사용하여 FP32를 INT8로 변환합니다. 속도 약 4배 향상이 가능하지만 캘리브레이션이 필요합니다. |

---

## 양자화 정밀도 비교

| 정밀도 | 비트 폭 | 상대 속도 | mAP 변화 | 캘리브레이션 | 용도 |
|--------|---------|----------|----------|-------------|------|
| FP32 | 32bit | 1x (기준) | 기준값 | 불필요 | 학습/디버깅 |
| FP16 | 16bit | ~2x | -0.01 이하 | 불필요 | **권장 (대부분의 경우)** |
| INT8 | 8bit | ~4x | -0.01~0.03 | **필요** | 극한 지연시간 요구 시 |

{% hint style="info" %}
이 워크샵에서는 FP16 양자화를 기본으로 사용합니다. INT8은 캘리브레이션 데이터셋 준비와 정확도 검증에 추가 시간이 필요하므로 선택 사항입니다.
{% endhint %}

---

## 모델 변환 실행

`lab/sim2real/convert_tensorrt.py` 스크립트를 사용하여 ONNX 모델을 TensorRT 엔진으로 변환합니다.

### FP16 변환 (권장)

```bash
python lab/sim2real/convert_tensorrt.py \
  --perception-model output/models/perception.onnx \
  --navigation-model output/models/navigation.onnx \
  --precision fp16 \
  --output-dir output/tensorrt/
```

### INT8 변환 (선택)

```bash
python lab/sim2real/convert_tensorrt.py \
  --perception-model output/models/perception.onnx \
  --navigation-model output/models/navigation.onnx \
  --precision int8 \
  --calibration-data output/data/calibration/ \
  --output-dir output/tensorrt-int8/
```

### 예상 출력

```
[INFO] Loading ONNX model: output/models/perception.onnx
[INFO] Building TensorRT engine with FP16 precision...
[INFO] Optimizing graph: 127 layers → 43 fused layers
[INFO] Auto-tuning kernels for NVIDIA L40S...
[INFO] Engine saved: output/tensorrt/perception_fp16.engine (28.3 MB)

[INFO] Loading ONNX model: output/models/navigation.onnx
[INFO] Building TensorRT engine with FP16 precision...
[INFO] Optimizing graph: 84 layers → 31 fused layers
[INFO] Engine saved: output/tensorrt/navigation_fp16.engine (12.1 MB)

[INFO] Running benchmark...
============================================================
Perception Model Benchmark
------------------------------------------------------------
  ONNX Runtime (FP32):  Latency = 12.3ms  |  81 FPS
  TensorRT (FP16):      Latency =  1.8ms  |  556 FPS
  Speedup: 6.8x
------------------------------------------------------------
Navigation Model Benchmark
------------------------------------------------------------
  ONNX Runtime (FP32):  Latency =  8.1ms  |  123 FPS
  TensorRT (FP16):      Latency =  1.2ms  |  833 FPS
  Speedup: 6.8x
============================================================
```

---

## 벤치마크 결과 해석

변환 스크립트는 자동으로 벤치마크를 수행합니다. 핵심 지표를 확인합니다.

### Latency (지연시간)

단일 추론에 걸리는 시간입니다. 실시간 로봇 제어에서 가장 중요한 지표입니다.

| 모델 | ONNX (FP32) | TensorRT (FP16) | TensorRT (INT8) |
|------|-------------|-----------------|-----------------|
| Perception | 12.3ms | **1.8ms** | 1.1ms |
| Navigation | 8.1ms | **1.2ms** | 0.8ms |
| **합계** | 20.4ms | **3.0ms** | 1.9ms |

### Throughput (처리량)

초당 처리 가능한 프레임 수입니다. 30 FPS 이상이면 실시간 제어가 가능합니다.

| 모델 | ONNX (FP32) | TensorRT (FP16) | 목표 |
|------|-------------|-----------------|------|
| Perception | 81 FPS | **556 FPS** | 30+ FPS |
| Navigation | 123 FPS | **833 FPS** | 30+ FPS |

### 정확도 (mAP)

양자화로 인한 정밀도 손실을 확인합니다.

| 모델 | ONNX (FP32) | TensorRT (FP16) | 차이 |
|------|-------------|-----------------|------|
| Perception | 0.853 | **0.849** | -0.004 |
| Navigation (성공률) | 94.2% | **93.8%** | -0.4% |

{% hint style="info" %}
FP16 양자화의 정확도 손실은 무시할 수 있는 수준입니다. 실제 배포에서 가장 많이 사용되는 정밀도입니다.
{% endhint %}

---

## Isaac Sim에서 TensorRT 모델 재검증

최적화된 TensorRT 모델이 시뮬레이션 환경에서도 동일하게 동작하는지 확인합니다.

```bash
python lab/sim2real/verify_tensorrt.py \
  --perception-engine output/tensorrt/perception_fp16.engine \
  --navigation-engine output/tensorrt/navigation_fp16.engine \
  --scenario warehouse_dynamic \
  --episodes 10
```

### 예상 출력

```
[INFO] Loading TensorRT engines...
[INFO] Running scenario: warehouse_dynamic (10 episodes)
[INFO] Episode  1/10: Success | Navigation time: 23.4s | Avg FPS: 487
[INFO] Episode  2/10: Success | Navigation time: 21.8s | Avg FPS: 492
...
[INFO] Episode 10/10: Success | Navigation time: 25.1s | Avg FPS: 479

============================================================
TensorRT Verification Summary
------------------------------------------------------------
  Success Rate:      10/10 (100%)
  Avg Navigation:    23.1s (ONNX baseline: 23.3s)
  Avg FPS:           485 (ONNX baseline: 79)
  Collisions:        0 (ONNX baseline: 0)
============================================================
[INFO] TensorRT model verification PASSED
```

---

## Jetson 디바이스 성능 예상치

{% hint style="info" %}
**Jetson Orin에서의 TensorRT 성능 예상치**

이 워크샵에서는 EC2 L40S에서 TensorRT 변환과 벤치마크를 수행합니다. 실제 Jetson Orin 디바이스에서의 예상 성능은 다음과 같습니다.

| 모델 | Jetson Orin Nano (8GB) | Jetson AGX Orin (64GB) |
|------|----------------------|----------------------|
| Perception (FP16) | ~8ms (125 FPS) | ~3ms (333 FPS) |
| Navigation (FP16) | ~5ms (200 FPS) | ~2ms (500 FPS) |
| 합계 | ~13ms (77 FPS) | ~5ms (200 FPS) |

Jetson Orin Nano에서도 30 FPS 요구사항을 충분히 충족합니다. TensorRT 엔진은 대상 GPU 아키텍처에 맞게 다시 빌드해야 하므로, Jetson 배포 시에는 디바이스에서 직접 엔진을 빌드하거나 cross-compilation을 사용합니다.
{% endhint %}

---

## 생성된 파일 확인

```bash
ls -la output/tensorrt/
```

```
output/tensorrt/
├── perception_fp16.engine    # Perception TensorRT 엔진 (28.3 MB)
├── navigation_fp16.engine    # Navigation TensorRT 엔진 (12.1 MB)
├── benchmark_report.json     # 벤치마크 결과 JSON
└── conversion_log.txt        # 변환 로그
```

다음 실습에서 이 TensorRT 엔진 파일들을 Isaac ROS Docker 이미지에 포함시킵니다.
