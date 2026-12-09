# YAIO (Yagoo, All In One)

KBO FA 계약을 세이버메트릭스와 시장 가격으로 판정하는 분석 서비스다. 장기 목표는 KBO 전반을 다루는 커뮤니티다.

## 만들려는 것

- 선수별 FA 적정 계약 금액과 거품도
- 연도별 FA 시장 거품 지수
- 다음 시즌 팀 순위 예측
- 모델 성적표: 과거 시즌 백테스트 결과 공개

## 현재 단계

데이터 수집과 분석 코드 구현을 함께 진행 중이다. 수집 방법과 컬럼 정의는 [data/README.md](data/README.md)에 있다.

- FA 계약 표는 최근 시장부터 거슬러 올라가며 채우고 있다.
- 분석 코드는 입력 검산부터 적정가 백테스트, 순위 시뮬레이션, 결과 보고서까지 구현했다. 선수와 구단 기록이 입력되면 결과가 나온다.
- 화면 구현 방식은 아직 정하지 않았다. 지금은 결과를 한 장짜리 HTML 보고서로 본다. 계약별 판정 그림, 거품 지수 차트, 순위 분포 표가 들어 있고 설치 없이 브라우저로 열린다.

## 구성

| 모듈 | 하는 일 |
| --- | --- |
| `yaio/paste.py` | 웹 페이지에서 복사한 기록 표를 CSV에 넣기 |
| `yaio/entry.py` | 아직 없는 기록을 급한 순서로 물어 가며 넣는 입력 도우미 |
| `yaio/validate.py` | 입력한 CSV의 형식과 산술 검산 |
| `yaio/coverage.py` | 수집 현황. FA 계약마다 예측에 필요한 기록이 들어왔는지 확인 |
| `yaio/league.py` | 시즌별 리그 상수(wOBA 가중치, FIP 상수, 1승당 득점) |
| `yaio/value.py` | 선수 가치 지표(WAR 근사치) |
| `yaio/projection.py` | 다음 시즌 성적 예측(Marcel 방식) |
| `yaio/fa_price.py` | FA 적정 금액과 구간, 계약 판정, 거품 지수, 연도별 순차 검증 |
| `yaio/standings.py` | 피타고리안 승률과 순위 몬테카를로 시뮬레이션 |
| `yaio/report.py` | 판정 목록, 거품 지수, 순위 예측과 순위 분포, 모델 성적표를 담은 HTML 보고서 |
| `yaio/pipeline.py` | 위 과정을 한 번에 실행해 `data/processed/`에 저장 |

## 방법과 한계

- 가치 지표는 FanGraphs의 WAR 계산식을 따른다. 기본 기록만 쓰므로 타자의 수비 득점과 구장 보정, 투수의 레버리지 보정은 없다.
- wOBA 가중치는 Tom Tango의 방식으로 시즌마다 리그 합계에서 구한다.
- 성적 예측은 Tom Tango의 Marcel 방식이다. 최근 세 시즌 가중 평균, 리그 평균으로의 회귀, 나이 보정만 쓴다.
- 적정 금액 모델은 그 해 시장보다 앞선 계약으로만 학습한다. 물가와 샐러리캡 변화는 아직 보정하지 않는다.
- 계약 연수는 보장 연수에 옵션 연수를 더해 센다. 발표 총액에 옵션 기간의 금액이 들어 있기 때문이다. 옵션이 실행되지 않을 가능성은 반영하지 않는다.
- 적정 금액 구간은 학습 계약의 오차 분포에서 가운데 80%를 잡은 것이다. 실제 총액이 구간보다 높으면 오버페이, 낮으면 염가로 판정한다.
- 모델마다 단순 기준선과 나란히 평가한다. 적정가는 "예측 WAR × 고정 단가", 성적 예측은 "직전 시즌 그대로", 순위는 "직전 시즌 승률 그대로"다.
- 순위 예측은 직전 시즌 득실점에서 출발하고, 구단을 옮긴 FA의 예측 WAR만 승수에 더하고 뺀다. 득실점이 아직 없는 구단은 실제 승률에서 출발한다. 그 밖의 선수 이동은 아직 반영하지 않는다.

## 실행

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
.venv\Scripts\python -m yaio.validate
.venv\Scripts\python -m yaio.coverage
.venv\Scripts\python -m yaio.pipeline
```

`yaio.validate`는 `data/raw/`의 입력값을 검산하고, `yaio.coverage`는 어떤 기록이 아직 없는지 보여 주고, `yaio.pipeline`은 결과 표를 계산해 `data/processed/`에 CSV와 `report.html`로 저장한다.

기록은 표를 복사한 뒤 `yaio.entry`(차례로 물어 주는 도우미)나 `yaio.paste`(표 하나씩)로 넣을 수 있다. 사용법은 [data/README.md](data/README.md)에 있다.

## 데이터

원본 기록 데이터는 이 저장소에 포함하지 않는다. `data/templates/`에는 컬럼 헤더만 있는 빈 템플릿이 있다.
