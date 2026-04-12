# 실습 3-2: 다양한 시나리오 테스트

단일 목표 지점 주행을 넘어, 다양한 난이도와 조건의 시나리오에서 로봇의 성능을 체계적으로 검증합니다.

---

## 시나리오 매트릭스

워크샵에서 제공하는 5가지 테스트 시나리오입니다.

| 시나리오 | 난이도 | 장애물 | 동적 | 설명 |
|---------|--------|--------|------|------|
| `empty_corridor` | Easy | 0 | No | 빈 복도 직선 주행. 기본 경로 추종 능력을 검증합니다. |
| `static_obstacles` | Medium | 10 | No | 정적 장애물 회피. 박스, 팔레트 등 고정 장애물 사이를 탐색합니다. |
| `dynamic_obstacles` | Hard | 5+3 | Yes | 이동하는 사람 5명과 포크리프트 3대가 있는 환경에서 동적 회피를 수행합니다. |
| `narrow_passage` | Hard | - | No | 폭 1.2m의 좁은 통로를 통과합니다. 정밀한 제어 능력이 필요합니다. |
| `multi_waypoint` | Hard | - | No | 5개 지점을 순서대로 순회합니다. 전체 경로 계획 능력을 검증합니다. |

```
시나리오 난이도 구성:

Easy     ████░░░░░░  empty_corridor
Medium   ██████░░░░  static_obstacles
Hard     ████████░░  dynamic_obstacles
Hard     ████████░░  narrow_passage
Hard     ████████░░  multi_waypoint
```

---

## Headless 모드 vs GUI 모드

대량의 시나리오를 테스트할 때는 두 가지 실행 모드를 선택할 수 있습니다.

| 모드 | 장점 | 단점 | 용도 |
|------|------|------|------|
| **Headless** | 렌더링 없이 빠르게 실행. GPU 리소스를 추론에 집중. | 시각적 확인 불가 | 배치 테스트, 대규모 자동화 |
| **GUI** | 실시간 시각적 확인 가능. 센서 데이터 시각화. | 속도가 느림. 렌더링에 GPU 사용. | 디버깅, 단건 확인 |

```bash
# Headless 모드 (배치 테스트용 - 권장)
python lab/simulation/run_scenarios.py --headless --num-runs 20

# GUI 모드 (시각적 확인용)
./isaac-sim.sh --exec lab/simulation/run_scenarios.py --num-runs 5
```

{% hint style="info" %}
Headless 모드는 GUI 대비 약 3-5배 빠르게 실행됩니다. 대량 테스트 시에는 Headless 모드를 권장합니다.
{% endhint %}

---

## 시나리오 테스트 실행

### 전체 시나리오 실행

모든 시나리오를 각 20회씩 반복 실행합니다. 총 100회(5 시나리오 x 20회)의 테스트가 수행됩니다.

```bash
python lab/simulation/run_scenarios.py \
  --num-runs 20 \
  --output output/simulation_results.json
```

| 파라미터 | 설명 | 기본값 |
|---------|------|--------|
| `--num-runs` | 시나리오당 반복 실행 횟수 | `10` |
| `--output` | 결과 저장 경로 | `output/simulation_results.json` |
| `--headless` | Headless 모드 활성화 | `False` |
| `--scenarios` | 특정 시나리오만 실행 (쉼표 구분) | 전체 |
| `--timeout` | 시나리오당 최대 실행 시간 (초) | `120` |

### 특정 시나리오만 실행

디버깅 시에는 특정 시나리오만 선택하여 실행할 수 있습니다.

```bash
# dynamic_obstacles 시나리오만 5회 실행
python lab/simulation/run_scenarios.py \
  --scenarios dynamic_obstacles \
  --num-runs 5 \
  --output output/simulation_results_dynamic.json
```

---

## 실행 중 진행 상황 모니터링

실행 중에는 tqdm 프로그레스 바로 진행 상황이 표시됩니다.

```
Testing scenarios:
  empty_corridor:     100%|████████████████████| 20/20 [02:15<00:00, 6.75s/run]
  static_obstacles:   100%|████████████████████| 20/20 [05:30<00:00, 16.50s/run]
  dynamic_obstacles:   45%|█████████░          |  9/20 [06:12<07:35, 41.38s/run]
```

각 시나리오 실행 후에는 간략한 결과가 출력됩니다.

```
[Run 9/20] dynamic_obstacles: COLLISION at t=45.2s (forklift)
  - Distance traveled: 12.3m / 18.5m (66.5%)
  - Min obstacle distance: 0.08m
```

---

## 결과 JSON 구조 확인

테스트가 완료되면 `output/simulation_results.json` 파일이 생성됩니다.

```json
{
  "metadata": {
    "timestamp": "2026-04-12T14:30:00Z",
    "num_runs_per_scenario": 20,
    "total_runs": 100,
    "instance_type": "g6e.4xlarge"
  },
  "scenarios": {
    "empty_corridor": {
      "success_rate": 1.0,
      "avg_completion_time": 15.2,
      "avg_path_efficiency": 0.95,
      "runs": [
        {
          "run_id": 1,
          "success": true,
          "completion_time": 14.8,
          "distance_traveled": 10.2,
          "optimal_distance": 10.0,
          "path_efficiency": 0.98,
          "min_obstacle_distance": null,
          "collision": false
        }
      ]
    },
    "dynamic_obstacles": {
      "success_rate": 0.75,
      "avg_completion_time": 42.5,
      "avg_path_efficiency": 0.72,
      "collision_count": 5,
      "collision_types": {
        "person": 2,
        "forklift": 3
      },
      "runs": [...]
    }
  },
  "summary": {
    "overall_success_rate": 0.85,
    "total_collisions": 7,
    "avg_path_efficiency": 0.82
  }
}
```

### 주요 메트릭 설명

| 메트릭 | 설명 |
|--------|------|
| `success_rate` | 성공적으로 목표에 도달한 비율 (0.0 ~ 1.0) |
| `completion_time` | 시작부터 목표 도달까지 소요 시간 (초) |
| `path_efficiency` | 최적 경로 대비 실제 경로의 효율성 (1.0에 가까울수록 좋음) |
| `min_obstacle_distance` | 주행 중 장애물과의 최소 거리 (미터) |
| `collision` | 충돌 발생 여부 |

{% hint style="success" %}
결과 JSON 파일이 정상적으로 생성되었다면 다음 실습(벤치마크 분석)으로 진행하세요.
{% endhint %}
