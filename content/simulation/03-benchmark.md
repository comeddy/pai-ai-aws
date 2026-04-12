# 실습 3-3: 성능 벤치마크 및 실패 분석

시뮬레이션 테스트 결과를 종합 분석하여 벤치마크 리포트를 생성하고, 실패 원인을 파악하여 개선 방향을 도출합니다.

---

## 벤치마크 리포트 생성

`lab/simulation/benchmark_report.py` 스크립트로 HTML 형식의 벤치마크 리포트를 생성합니다.

```bash
python lab/simulation/benchmark_report.py \
  --input output/simulation_results.json \
  --output output/benchmark_report.html
```

| 파라미터 | 설명 | 기본값 |
|---------|------|--------|
| `--input` | 시뮬레이션 결과 JSON 경로 | `output/simulation_results.json` |
| `--output` | 벤치마크 리포트 출력 경로 | `output/benchmark_report.html` |

리포트 생성이 완료되면 DCV 세션에서 브라우저로 확인할 수 있습니다.

```bash
# DCV에서 브라우저로 리포트 열기
xdg-open output/benchmark_report.html
```

---

## 리포트 결과 해석

### 성공률 기준

| 성공률 | 평가 | 설명 |
|--------|------|------|
| 90% 이상 | 우수 | 실제 배포 가능 수준 |
| **80% 이상** | **양호** | 워크샵 목표 달성 기준 |
| 60% 이상 | 보통 | 추가 학습 또는 파라미터 조정 필요 |
| 60% 미만 | 미흡 | 모델 재학습 또는 아키텍처 변경 검토 필요 |

### 시나리오별 성능 차이 분석

리포트에는 시나리오별로 다음 차트가 포함됩니다.

```
시나리오별 성공률:

empty_corridor     ████████████████████ 100%
static_obstacles   █████████████████░░░  85%
dynamic_obstacles  ███████████████░░░░░  75%
narrow_passage     ████████████████░░░░  80%
multi_waypoint     ██████████████░░░░░░  70%
───────────────────────────────────────────
전체 평균                                82%
```

- **Easy 시나리오**(empty_corridor)에서 성공률이 낮다면 기본적인 경로 추종에 문제가 있는 것입니다.
- **Medium 시나리오**(static_obstacles)에서 실패한다면 Perception 모델의 장애물 탐지 성능을 확인해야 합니다.
- **Hard 시나리오**에서의 실패는 예상 범위 내이며, 실패 패턴을 분석하는 것이 중요합니다.

### 충돌 패턴 분석

리포트의 충돌 분석 섹션에서 확인할 수 있는 내용입니다.

| 분석 항목 | 확인 사항 |
|-----------|-----------|
| 충돌 위치 히트맵 | 특정 영역에 충돌이 집중되는지 확인 |
| 충돌 시점 분포 | 주행 초반/중반/후반 중 어디에서 충돌이 발생하는지 |
| 충돌 대상 분류 | 정적 장애물 vs 동적 장애물 충돌 비율 |
| 속도-충돌 상관관계 | 고속 주행 시 충돌이 증가하는지 |

---

## 실패 분석 방법론

### 1단계: 어떤 시나리오에서 주로 실패하는가?

```
실패 분포:
  dynamic_obstacles:  5회 (전체 실패의 45%)
  multi_waypoint:     3회 (전체 실패의 27%)
  narrow_passage:     2회 (전체 실패의 18%)
  static_obstacles:   1회 (전체 실패의 9%)
```

### 2단계: 공통 실패 원인 파악

| 실패 유형 | 원인 | 영향 시나리오 |
|-----------|------|---------------|
| **동적 장애물 반응 지연** | Navigation 정책의 반응 속도 부족 | dynamic_obstacles |
| **좁은 공간 통과 실패** | LiDAR 해상도 한계로 정밀 제어 어려움 | narrow_passage |
| **경로 비효율** | 장거리 경로 계획 시 지역 최적에 빠짐 | multi_waypoint |
| **Perception 오탐지** | 그림자나 반사를 장애물로 인식 | static_obstacles |

### 3단계: 개선 방향 제안

- **동적 장애물 대응 강화**: 학습 시 동적 장애물 비율을 높이거나, 반응 속도에 대한 보상을 증가
- **좁은 공간 정밀 제어**: 저속 주행 시의 보상 함수를 조정하거나, LiDAR 데이터 전처리 개선
- **장거리 경로 계획**: 글로벌 플래너와 로컬 플래너를 분리하는 계층적 접근 고려
- **Perception 오탐지 감소**: 학습 데이터에 어려운 네거티브 샘플(그림자, 반사) 추가

---

## S3에 리포트 업로드

생성된 벤치마크 리포트를 S3에 업로드하여 보존합니다.

```bash
# 벤치마크 리포트와 시뮬레이션 결과를 S3에 업로드
aws s3 cp output/benchmark_report.html \
  s3://${BUCKET_NAME}/results/benchmark_report.html

aws s3 cp output/simulation_results.json \
  s3://${BUCKET_NAME}/results/simulation_results.json
```

```bash
# 업로드 확인
aws s3 ls s3://${BUCKET_NAME}/results/
```

---

## 직접 해보기

시간이 남는다면 다음을 시도해 보세요.

### 새 시나리오 추가

`lab/simulation/run_scenarios.py`의 시나리오 설정을 수정하여 커스텀 시나리오를 만들 수 있습니다.

```python
# 예: 매우 빠른 포크리프트가 있는 시나리오
CUSTOM_SCENARIOS = {
    "fast_forklift": {
        "difficulty": "extreme",
        "static_obstacles": 3,
        "dynamic_obstacles": [
            {"type": "forklift", "speed": 3.0, "count": 5}  # 기본 속도의 2배
        ],
        "corridor_width": 2.0,
    }
}
```

### 파라미터 조정

- `--num-runs`를 50 이상으로 늘려 더 신뢰성 있는 통계를 얻어보세요.
- `--timeout`을 변경하여 시간 제한의 영향을 확인해 보세요.
- 특정 실패 시나리오만 GUI 모드로 실행하여 시각적으로 원인을 분석해 보세요.

```bash
# 실패가 많은 시나리오를 GUI 모드로 상세 분석
./isaac-sim.sh --exec lab/simulation/run_scenarios.py \
  --scenarios dynamic_obstacles \
  --num-runs 3
```

---

{% hint style="info" %}
**실제 로보틱스에서의 시뮬레이션 검증 프로세스**

실제 로보틱스 개발에서는 **Sim-to-Real Gap**(시뮬레이션과 현실 사이의 차이)을 줄이기 위해 다음과 같은 프로세스를 따릅니다.

1. **Domain Randomization**: 시뮬레이션에서 조명, 텍스처, 물리 파라미터 등을 랜덤하게 변경하여 학습 데이터의 다양성을 확보합니다.
2. **Progressive Validation**: Easy → Medium → Hard 순서로 점진적으로 난이도를 높이며 검증합니다.
3. **Regression Testing**: 모델을 업데이트할 때마다 이전에 통과한 시나리오를 재검증합니다.
4. **Safety Envelope**: 실제 배포 시 시뮬레이션 성공률의 일정 마진(예: 95% 이상)을 요구합니다.

이 워크샵의 시뮬레이션 검증 과정은 이러한 실무 프로세스를 간소화한 버전입니다.
{% endhint %}
