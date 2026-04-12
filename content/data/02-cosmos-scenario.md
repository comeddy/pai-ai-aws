# 02. NVIDIA Cosmos로 시나리오 다양화

NVIDIA Cosmos World Foundation Model을 활용하여 기본 창고 환경을 다양한 조건으로 변형합니다.

---

## Cosmos World Foundation Model 심화

### World Model이란?

World Model은 **물리 세계의 동작을 이해하는 AI 모델**입니다. 일반적인 이미지 생성 모델과 달리, World Model은 다음을 이해합니다:

- **물리적 일관성**: 중력, 조명의 반사, 그림자 방향 등이 물리 법칙에 맞아야 함
- **공간적 일관성**: 객체 간의 상대적 위치, 크기 비율이 유지되어야 함
- **시간적 일관성**: 동영상의 경우 프레임 간 연속성이 유지되어야 함

### Cosmos의 동작 방식

```
[입력]                    [Cosmos]                    [출력]
기본 창고 장면     →   World Foundation Model   →   변형된 장면들
이미지/비디오            (물리 세계 이해)              (다양한 조건)
```

| 구분 | 설명 |
|------|------|
| **입력** | Isaac Sim에서 렌더링한 기본 장면 이미지 또는 비디오 |
| **처리** | 물리적으로 타당한 방식으로 환경 파라미터를 변형 |
| **출력** | 조명, 장애물, 텍스처 등이 변경된 다양한 장면 |

### 기존 DR과의 차이

기존 Domain Randomization에서는 "조명 강도를 0.5~1.5 사이에서 균일 분포로 샘플링"과 같은 규칙을 사람이 직접 정의해야 했습니다. Cosmos는 학습된 World Model을 기반으로 **물리적으로 사실적인 변형을 자동으로 생성**합니다.

예를 들어:
- 오전 햇빛이 창문으로 들어오는 장면 → 오후 역광 장면으로 자연스럽게 변환
- 깨끗한 창고 바닥 → 먼지, 오염, 물 웅덩이 등 현실적인 바닥 텍스처 적용
- 정리된 선반 배치 → 실제 창고처럼 약간 어수선한 배치로 변형

---

## 스크립트 실행

### 준비

Isaac Sim 컨테이너 내부에서 `lab/data/cosmos_generate.py` 스크립트를 실행합니다.

### 실행 명령어

```bash
./isaac-sim.sh --exec lab/data/cosmos_generate.py \
  --input output/warehouse_scene.usd \
  --output-dir output/cosmos_variants \
  --num-variants 10
```

### 주요 파라미터

| 파라미터 | 기본값 | 설명 |
|----------|--------|------|
| `--input` | (필수) | 기본 장면 USD 파일 경로 |
| `--output-dir` | `output/cosmos_variants` | 변형 장면 출력 디렉토리 |
| `--num-variants` | `10` | 생성할 변형 수 |

### 변형 옵션

Cosmos는 다음과 같은 변형을 적용합니다.

| 변형 카테고리 | 항목 | 예시 |
|-------------|------|------|
| **조명** | 강도, 방향, 색온도 | 밝은 형광등 → 어두운 작업등 |
| **장애물** | 추가/제거, 위치 변경 | 새로운 박스 추가, 팔레트 위치 이동 |
| **텍스처** | 바닥, 벽, 객체 재질 | 콘크리트 바닥 → 에폭시 코팅 바닥 |

---

## 결과 확인

스크립트 실행이 완료되면 출력 디렉토리에 변형된 장면들이 저장됩니다.

```bash
ls output/cosmos_variants/
```

출력 예시:

```
variant_000.usd
variant_001.usd
variant_002.usd
...
variant_009.usd
generation_metadata.json
```

### 기본 환경 vs 변형 환경 비교

생성된 변형들을 기본 환경과 비교하면 다음과 같은 차이를 확인할 수 있습니다.

| 항목 | 기본 환경 | 변형 예시 1 | 변형 예시 2 |
|------|----------|------------|------------|
| 조명 | 균일한 형광등 | 창문에서 들어오는 자연광 | 어두운 비상등만 켜진 상태 |
| 바닥 | 깨끗한 콘크리트 | 기름 얼룩이 있는 바닥 | 에폭시 코팅된 광택 바닥 |
| 장애물 | 15개 규칙 배치 | 20개 불규칙 배치 | 10개 밀집 배치 |
| 분위기 | 밝고 균일 | 그림자가 강한 고대비 | 전체적으로 어두운 저조도 |

<!-- TODO: 실제 렌더링 이미지 추가 -->
<!-- ![기본 환경](../../assets/data/base_scene.png) -->
<!-- ![변형 환경 1](../../assets/data/variant_001.png) -->
<!-- ![변형 환경 2](../../assets/data/variant_002.png) -->

### 메타데이터 확인

`generation_metadata.json` 파일에서 각 변형의 세부 파라미터를 확인할 수 있습니다.

```bash
cat output/cosmos_variants/generation_metadata.json | python -m json.tool
```

```json
{
  "base_scene": "output/warehouse_scene.usd",
  "num_variants": 10,
  "variants": [
    {
      "id": "variant_000",
      "lighting": {"intensity": 1.3, "color_temp": 5500},
      "obstacles_added": 5,
      "texture_changes": ["floor", "wall"]
    }
  ]
}
```

{% hint style="warning" %}
**Cosmos API 비용 안내**: Cosmos API는 호출 시 비용이 발생할 수 있습니다. 워크샵에서는 제한된 수의 변형(10개)만 생성하도록 설정되어 있습니다. 대규모 데이터 생성이 필요한 경우 비용을 사전에 확인하세요. 워크샵 환경에서는 사전 구성된 API 크레딧이 제공됩니다.
{% endhint %}

---

## 다음 단계

다양한 환경 변형이 준비되었습니다. [03. Replicator 센서 데이터 수집](03-replicator-data.md)으로 진행하여 대규모 합성 데이터를 생성합니다.
