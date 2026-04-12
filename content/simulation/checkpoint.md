# Checkpoint: Stage 3 시뮬레이션 검증

시뮬레이션 검증 단계를 건너뛰거나, 실습 중 문제가 발생한 경우 사전 생성된 결과물을 사용하여 다음 단계로 진행할 수 있습니다.

---

## 사전 생성된 결과물 다운로드

```bash
aws s3 cp s3://pai-workshop-public/checkpoints/stage3/ output/ --recursive
```

---

## 제공 내용

다운로드되는 파일은 다음과 같습니다.

| 파일 | 설명 |
|------|------|
| `output/models/perception.onnx` | 시뮬레이션 검증을 통과한 Perception 모델 |
| `output/models/navigation.onnx` | 시뮬레이션 검증을 통과한 Navigation 정책 |
| `output/simulation_results.json` | 5개 시나리오 x 20회 테스트 결과 |
| `output/benchmark_report.html` | 벤치마크 분석 리포트 |

### 검증 결과 요약

사전 생성된 결과물의 성능은 다음과 같습니다.

```
시나리오별 성공률:

empty_corridor     ████████████████████ 100%  (20/20)
static_obstacles   ██████████████████░░  90%  (18/20)
dynamic_obstacles  ████████████████░░░░  80%  (16/20)
narrow_passage     █████████████████░░░  85%  (17/20)
multi_waypoint     ███████████████░░░░░  75%  (15/20)
─────────────────────────────────────────────
전체 평균                                86%  (86/100)
```

---

## 다운로드 확인

```bash
# 파일 존재 여부 확인
ls -la output/models/perception.onnx
ls -la output/models/navigation.onnx
ls -la output/simulation_results.json
ls -la output/benchmark_report.html
```

{% hint style="success" %}
모든 파일이 정상적으로 다운로드되었다면 [Stage 4: Sim2Real 배포](../sim2real/README.md)로 진행하세요.
{% endhint %}
