# mfin — 블랙-숄즈 · HJB 기반 포트폴리오 추천 시스템

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Status](https://img.shields.io/badge/Status-Engine%20End--to--End-success)](#-진행-현황-및-로드맵)
[![Doc](https://img.shields.io/badge/Docs-구현방안%20%7C%20설계대안-blue)](#-관련-문서)

> **2026-2 수학탐구 프로젝트**  
> 금융수학(블랙-숄즈 PDE, Merton HJB 최적제어)과 인공지능(PINN)을 결합한 S&P 500 동적 자산배분 시스템  
> 
> - **관련 문서**: [구현방안.md](구현방안.md) (전체 설계 상세) · [설계대안.md](설계대안.md) (설계 대안 및 채택 근거)

---

## 📌 목차
1. [프로젝트 개요](#-프로젝트-개요)
2. [전체 시스템 아키텍처](#-전체-시스템-아키텍처)
3. [진행 현황 및 로드맵](#-진행-현황-및-로드맵)
4. [설치 및 개발 환경](#-설치-및-개발-환경)
5. [폴더 및 파일 구조](#-폴더-및-파일-구조)
6. [실행 가이드](#-실행-가이드)
   - [테스트 실행](#1-테스트-실행)
   - [모듈 A 실험 (표·그래프 생성)](#2-모듈-a-실험-표그래프-생성)
   - [옵션 데이터 수집 및 자동화](#3-옵션-데이터-수집-및-자동화)
   - [백테스트 (모듈 D)](#4-백테스트-모듈-d)
   - [오늘 기준 추천 (모듈 C)](#5-오늘-기준-추천-모듈-c)
   - [모듈 B 실험 (엔진, PINN 연구)](#6-모듈-b-실험)
   - [결과 확인 앱 (Streamlit)](#7-결과-확인-앱-streamlit)
7. [모듈 A 핵심 수학적 설계 (보고서 요약)](#-모듈-a-핵심-수학적-설계-보고서-요약)
8. [모듈 B·C 핵심 설계 (보고서 요약)](#-모듈-bc-핵심-설계-보고서-요약)
9. [알려진 제약 및 엔지니어링 고려사항](#-알려진-제약-및-엔지니어링-고려사항)

---

## 💡 프로젝트 개요

`mfin`은 시장의 파생상품 가격으로부터 내재된 위험(변동성 기간구조)을 역산하고, 이를 거시적 제약 조건 하에서 **HJB(Hamilton-Jacobi-Bellman) 확률제어 방정식**을 통해 최적의 포트폴리오 비중으로 변환하는 엔드투엔드 퀀트 자산배분 시스템입니다.

### 2-Track 설계 철학
- **운용 엔진 (Production Engine)**: 검증된 수치해석/해석해(Brent 역산, FDM, 볼록 최적화 QP)로 안정적인 추천을 도출합니다.
- **연구 비교 모듈 (Research Modules)**: 물리 정보 신경망(**PINN**) 및 연산자 학습(**DeepONet**)을 같은 문제에 적용하여 정확도, 속도, 고차원 확장성을 정량 비교합니다.

---

## 🏗 전체 시스템 아키텍처

```mermaid
flowchart TD
    subgraph DataLayer ["1. 데이터 계층 (Data Layer)"]
        D1["yfinance / Alpaca API"] --> D2["^SPX 옵션체인<br/>(풋-콜 패리티 정제)"]
        D1 --> D3["VIX 기간구조<br/>(^VIX9D ~ ^VIX1Y)"]
        D1 --> D4["무위험금리 (^IRX) &<br/>섹터 ETF 시세"]
    end

    subgraph ModuleA ["2. 모듈 A: 변동성 역문제 (구현 완료)"]
        direction TB
        D2 --> A_Engine["[엔진] Brent 역산 + LSM 적합<br/>→ 내재변동성 기간구조"]
        D2 --> A_PINN["[연구] 역방향 BS-PINN<br/>(특이점 분리 + 영역 스케일링)"]
        A_Engine --> A_Out["선도변동성 곡선 σ_fwd(t)"]
        A_PINN -. "벤치마크 비교" .-> A_Engine
    end

    subgraph MarketState ["3. 시장 상태 함수 u"]
        A_Out --> U["u(t) = { σ_fwd(t), s_i, μ_i(t), R, r, γ }"]
        D3 --> U
        D4 --> U
    end

    subgraph ModuleB ["4. 모듈 B: HJB 최적제어 (엔진 완료)"]
        U --> B_Engine["[엔진] B1 Merton 구간 QP<br/>B2 행렬 Riccati (+ FDM 교차검증)"]
        U -.-> B_Neural["[연구] B2 PINN 차원 확장 (n≤10, 완료)<br/>B1 PI-DeepONet (완료)"]
        B_Neural -. "벤치마크 비교" .-> B_Engine
        B_Engine --> TargetWeight["최적 목표 비중 π*<br/>+ 체결 스케줄 ν*(t)"]
    end

    subgraph ModuleCD ["5. 모듈 C & D: 추천 및 검증 (1차 완료)"]
        TargetWeight --> C["[모듈 C] 추천 엔진<br/>비중 · 위험 리포트 · 체결 계획"]
        C --> D["[모듈 D] 월간 Rolling 백테스트 2021–2025"]
    end

    style ModuleA stroke:#2b7de9,stroke-width:2px
    style ModuleB stroke:#2b7de9,stroke-width:2px
    style ModuleCD stroke:#2b7de9,stroke-width:2px
```

---

## 📈 진행 현황 및 로드맵

| 단계 | 모듈 | 내용 | 상태 | 비고 |
| :--- | :--- | :--- | :---: | :--- |
| **Step 1** | **데이터 계층** | 옵션체인 정제, VIX 기간구조, 캐시 시스템, 옵션체인 스냅샷 자동 수집(GitHub Actions) | ✅ 완료 | 2026-11-30 예약 지연 대응(매시 실행·그날 최고 품질 유지). 장중 스냅샷 11일 저장(12/02, 12/07–12/18, 12/03·04 누락). 12-21 예약 수집 종료(수동 실행만) |
| **Step 1** | **모듈 A (변동성)** | 블랙-숄즈 역문제 (해석해 적합 vs 역방향 PINN) | ✅ 완료 | 특이점 분리(Bachelier) 적용 |
| **Step 2** | **모듈 B 엔진** | Merton 해석해·제약 QP, 다자산 Almgren–Chriss Riccati, n=1·2 FDM 교차검증 | ✅ 완료 | 2026-11-15 |
| **Step 2** | **모듈 B 연구 (B2)** | 다자산 Almgren–Chriss PINN 차원 확장(n=1→10), 기준해 ablation | ✅ 완료 | 2026-11-19, n=10까지 오차 0.25% 미만 |
| **Step 2** | **모듈 B 연구 (B1)** | Merton PI-DeepONet (CRRA 분리, 라벨 없는 HJB 학습), `solver="neural"` 연결, 엔진 대비 평가·백테스트 | ✅ 완료 | 2026-11-30. 효용 손실 연 3bp, 비중 L1 목표(1e-2)는 미달 |
| **Step 3** | **모듈 C (추천 엔진)** | 상태 추정, 목표 비중, 위험 리포트, 체결 스케줄 | ✅ 1차 완료 | 실시간 CLI 포함 |
| **Step 3** | **결과 확인 앱** | Streamlit 3탭: 오늘의 추천, 추천 근거, 백테스트 비교 | ✅ 1차 완료 | `python -m mfin.app` |
| **Step 4** | **모듈 D (백테스트)** | 2021–2025 rolling 백테스트, 5개 전략 비교, AC 충격비용 차감, ablation(γ·AUM×체결 방식·리밸런싱 주기) | ✅ 2차 완료 | 2026-11-30. 엔진 대 DeepONet 비교는 6절. Sharpe 부트스트랩 검정 2026-12-06. 국면별(상승·횡보·하락) 백테스트 2026-12-09. 최대낙폭 분석(하락 구간·고정 비중 비교) 2026-12-19. 체결 Monte Carlo는 해석적 평균–분산(ablation)으로 대체 |
| **Step 4** | **모듈 D (모의운용)** | Alpaca Paper 연동: 하루 한 번 엔진 비중 반영, 2%p 임계치, 3분할 주문, 체결·슬리피지 기록, 규칙별 사후 비교 | ✅ 완료 | 2026-12-07 ~ 12-18(ET) 10거래일 운용 후 종료. 결과는 실행 가이드 4절 "모의운용" |

---

## 💻 설치 및 개발 환경

가상환경(`.venv`)은 저장소에 포함되지 않으므로(`.gitignore` 대상) 아래 단계에 따라 만듭니다.

> [!NOTE]
> PyTorch는 CPU 전용 빌드로 설치하여 패키지 용량과 종속성 충돌을 최소화했습니다.

```powershell
# 1. 가상환경 생성
python -m venv .venv

# 2. PyTorch (CPU 전용) 설치
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu

# 3. 개발용 의존성 및 mfin 패키지 editable 설치
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 4. (선택) 결과 확인 앱용 Streamlit
.\.venv\Scripts\python.exe -m pip install -e ".[app]"
```

*이후 모든 Python 명령은 가상환경 인터프리터(`.\.venv\Scripts\python.exe`, 이하 `python`)로 실행합니다.*

---

## 📁 폴더 및 파일 구조

```
project/
├── src/mfin/                     # 핵심 소스코드 패키지
│   ├── data/                     # [데이터 계층] 시세 수집, 전처리, 캐싱
│   │   ├── cache.py              #   - parquet 로컬 캐시 및 지수 백오프 재시도
│   │   ├── loaders.py            #   - 주가, 무위험금리(^IRX → 연속복리 r) 로더
│   │   ├── vix_term.py           #   - VIX 기간구조 수집 (9일, 30일, 3개월, 6개월, 1년)
│   │   ├── option_chain.py       #   - SPX 체인 수집, 풋-콜 패리티(F, D 추정), OTM 환산
│   │   └── snapshot_collector.py #   - 일일 옵션체인 스냅샷 수집 (장중·신선도 판정 후 저장)
│   ├── engine/                   # [운용 엔진] 전통적 금융수학 수치 알고리즘
│   │   ├── bs_analytic.py        #   - Black-76 / 블랙-숄즈 해석해 및 Greeks 계산
│   │   ├── implied_vol.py        #   - Brent 역산 내재변동성, 상수 σ 최소제곱 적합
│   │   ├── vol_term.py           #   - ATM 변동성 기간구조, 국소 선도변동성 곡선 σ_fwd(t)
│   │   ├── merton.py             #   - B1: Merton 계수, 정확한 제약 QP(NNLS), 구간 정책, 가치함수
│   │   ├── riccati_ac.py         #   - B2: 다자산 Almgren–Chriss 행렬 Riccati (ODE + 닫힌 해)
│   │   └── fdm_hjb.py            #   - B2: n=1·2 Godunov 풍상 FDM (Riccati 교차검증)
│   ├── portfolio/                # [모듈 C] 추천 엔진
│   │   ├── estimators.py         #   - Ledoit–Wolf 상관, EWMA 배율, 기대수익 모형, VIX/옵션 선도분산
│   │   ├── risk.py               #   - 변동성, VaR/CVaR, 위험기여도, 보호적 풋 비용
│   │   ├── execution.py          #   - 주문 수량, 충격 행렬 Λ, 체결 스케줄
│   │   └── engine.py             #   - recommend() (solver 선택), 실시간 상태, CLI
│   ├── backtest/                 # [모듈 D] Rolling-window 백테스트와 분석
│   │   ├── strategies.py         #   - SPY B&H, 1/N, Markowitz, Merton(EWMA), 제안 모델(VIX)
│   │   ├── rolling.py            #   - 설정 로딩, 데이터 정렬, 시뮬레이션 루프, 결과 저장
│   │   ├── metrics.py            #   - CAGR, Sharpe, Sortino, MDD, Calmar, 회전율, 비용 손실
│   │   ├── costs.py              #   - 비례비용 + 체결 방식별 기대 일시충격비용 (none·immediate·twap·ac)
│   │   ├── ablation.py           #   - γ, 운용자산 × 체결 방식, 리밸런싱 주기 ablation
│   │   ├── bootstrap.py          #   - Sharpe 차이 정상 부트스트랩 검정 (Holm 보정, Memmel 대조)
│   │   ├── regimes.py            #   - 국면별(상승·횡보·하락) 구간 백테스트
│   │   ├── vol_input.py          #   - 변동성 입력(VIX vs EWMA) 효과 분해 (산포·타이밍)
│   │   ├── drawdowns.py          #   - 최대낙폭 분석: 하락 구간별 손실, 고정 비중 비교, MDD 차이 부트스트랩
│   │   └── report_figures.py     #   - 최종 보고서 그림(PDF)·표 (저장된 결과만 사용)
│   ├── live/                     # [모듈 D] Alpaca Paper 모의운용
│   │   ├── alpaca_client.py      #   - 브로커 인터페이스와 Alpaca Paper 구현 (paper 엔드포인트 전용)
│   │   ├── paper_trader.py       #   - 하루 한 번 목표 비중 반영 (2%p 임계치, 3분할 주문, CSV 기록)
│   │   └── paper_compare.py      #   - 리밸런싱 규칙별 사후 비교, 실행 손실(분할 대기·체결) 분해
│   ├── app/                      # [결과 확인 앱] Streamlit (python -m mfin.app)
│   │   ├── main.py               #   - 화면: 오늘의 추천 / 추천 근거 / 백테스트 비교
│   │   ├── data.py               #   - 추천·백테스트 결과를 표와 그림용 데이터로 변환, 해석 문장
│   │   └── charts.py             #   - Altair 그림 (라이트·다크 팔레트)
│   ├── pinn/                     # [연구 모듈] 물리 정보 신경망 (PINN)
│   │   ├── core.py               #   - MLP 아키텍처, Autograd 미분, Adam → L-BFGS 최적화
│   │   ├── bs_inverse.py         #   - 블랙-숄즈 역방향 PINN (특이점 분리 기법 탑재)
│   │   └── ac_multi.py           #   - B2: 다자산 Almgren–Chriss HJB PINN (차원 확장 실험)
│   ├── deeponet/                 # [연구 모듈] B1: Merton HJB용 Physics-Informed DeepONet
│   │   ├── function_sampler.py   #   - 입력 함수 u 표본기 (2020년 이전 시장 상태 기반, 누수 방지)
│   │   ├── model.py              #   - DeepONet (정책·가치 헤드, 닫힌 형태 branch 특성)
│   │   └── merton_hjb.py         #   - HJB 손실·학습, 엔진 기준해, solver="neural" 추론(분포 밖이면 QP 대체)
│   ├── experiments/              # [실험 및 시각화]
│   │   ├── module_a.py           #   - 합성/실데이터 벤치마크 실험 및 표/그래프 생성
│   │   ├── module_a_robustness.py #  - 잡음·smile에 대한 PINN 편향 진단 및 손실 가중치 실험
│   │   └── module_b.py           #   - Riccati 차원 확장, FDM 수렴, Merton γ 비교, PINN 차원 확장, PI-DeepONet
│   └── paths.py                  # 프로젝트 루트·캐시·결과 경로 (환경변수 MFIN_ROOT로 바꿀 수 있음)
├── .github/workflows/snapshot.yml # 옵션체인 스냅샷 수집 (GitHub Actions → data-snapshots 브랜치, 12-21부터 수동 실행만)
├── .github/workflows/paper_trade.yml # 모의운용 (cron-job.org가 workflow_dispatch로 실행 → paper-trading 브랜치)
├── configs/main.toml             # 백테스트 설정 (유니버스, 기간, γ, 비용, 체결)
├── .streamlit/config.toml        # 앱 설정 (localhost 전용, 사용 통계 끔)
├── tests/                        # 단위 및 통합 테스트 (pytest)
├── data_cache/                   # 다운로드 캐시 및 일일 스냅샷 (gitignore 대상)
├── results/                      # 실험 결과 표(.csv), 차트(.png), 보고서 그림(.pdf)
├── 구현방안.md                   # 전체 아키텍처 및 구현 세부 계획서
└── 설계대안.md                   # 방법론 비교 및 의사결정 근거 보고서
```

---

## 🚀 실행 가이드

### 1. 테스트 실행
Pytest 마커(`slow`, `network`)를 통해 필요한 범위의 테스트를 선택 실행합니다.

```powershell
# 1) 빠른 단위 테스트 (기본 권장, 219개, 약 10초, 네트워크 불필요)
python -m pytest

# 2) 신경망 학습 검증 3개 (CPU 기준 1–3분): 역방향 BS-PINN·AC PINN(합성 데이터),
#    DeepONet 대 QP(2021–2025 실제 상태라 첫 실행 때 시세를 내려받으므로 네트워크 필요)
python -m pytest -m slow

# 3) 실시간 금융 API 연동 스모크 테스트 (네트워크 필요)
python -m pytest -m network
```

---

### 2. 모듈 A 실험 (표·그래프 생성)
실험 스크립트를 실행하면 `results/module_a/` 디렉터리에 비교 표와 시각화 차트가 자동으로 생성됩니다.

```powershell
# [실험 1] 합성 데이터 (Ground Truth 대비 PINN vs 엔진 정확도 비교, 약 15분)
python -m mfin.experiments.module_a --synthetic

# [실험 2] S&P 500 실시장 데이터 (약 10~15분)
python -m mfin.experiments.module_a --live

# [빠른 확인용] 실데이터 학습 epoch 축소 버전 (약 5분)
python -m mfin.experiments.module_a --live --fast

# [실험 2, 저장된 장중 스냅샷] 주말·장외에는 Yahoo가 호가를 지우므로 수집해 둔 체인을 쓴다 (약 18분)
python -m mfin.experiments.module_a --live --snapshot data_cache/snapshots/SPX_20261202.parquet

# 저장된 live_* 결과의 요약만 다시 만들기 (학습 없음): 시세 출처 비율, 1개월 평균 변동성 ATM 대 VIX
python -m mfin.experiments.module_a --summarize                     # results/module_a/live_*/vol_summary.csv
```

`--snapshot`을 주면 무위험금리와 VIX 기간구조도 시세 날짜 기준으로 맞춥니다. 2026-12-02 11:45 ET 스냅샷(OTM 호가 3,042개 중 3,030개가 매수·매도 중간가) 결과는 `results/module_a/live_20261202/`에 있습니다.

| 만기 | Brent ATM | 엔진 LSM | 역방향 PINN | PINN − Brent (vol pt) | PINN − 엔진 (vol pt) |
|---|---:|---:|---:|---:|---:|
| 2026-12-09 (T=0.02) | 14.63% | 14.96% | 14.98% | +0.35 | +0.01 |
| 2026-12-31 (T=0.08) | 14.82% | 14.90% | 15.29% | +0.46 | +0.39 |
| 2027-02-26 (T=0.24) | 15.69% | 15.85% | 15.80% | +0.10 | −0.05 |
| 2027-05-21 (T=0.47) | 16.66% | 16.68% | 16.72% | +0.06 | +0.04 |
| 2027-11-19 (T=0.96) | 17.66% | 17.70% | 17.77% | +0.11 | +0.07 |

- 주말 체인(11/06, 전부 마지막 체결가)에서는 PINN − Brent가 최대 1.21 vol pt였는데, 장중 호가로는 0.46 vol pt로 줄었습니다.
- PINN과 엔진(같은 밴드의 상수 σ 최소제곱)은 5개 중 4개 만기에서 0.07 vol pt 이내입니다. 연말 만기(T=0.08)만 0.39 vol pt 벌어졌는데, L-BFGS 마지막 단계에서 σ가 0.1505 → 0.1529로 움직인 채 끝나 수렴이 덜 된 것으로 보입니다.
- 같은 날 VIX 지수들은 ATM 내재변동성보다 3–5 vol pt 높습니다(1개월 VIX 18.4% 대 ATM 14.9%). VIX는 OTM 풋까지 넣는 분산 스왑 방식이라 skew만큼 ATM보다 높게 나옵니다. 백테스트의 proposed(VIX 입력)가 현금을 많이 드는 이유 중 하나이고, 모의운용(옵션체인 ATM 입력)과의 차이를 만드는 요인입니다.

---

### 3. 옵션 데이터 수집 및 자동화
yfinance는 과거 옵션체인을 주지 않으므로, 매 거래일 **미국 장중**에 SPX 옵션체인 전체를 스냅샷으로 저장해 둡니다. 놓친 날은 나중에 받을 수 없습니다.

#### 자동 수집: GitHub Actions (PC가 꺼져 있어도 동작)
[.github/workflows/snapshot.yml](.github/workflows/snapshot.yml)이 평일에 매시 실행되어, 결과를 이 저장소의 **`data-snapshots` 브랜치** `snapshots/` 폴더에 커밋했습니다(하루 약 300KB).

> **종료:** 실험이 끝나 2026-12-21에 예약 실행을 지웠습니다. 저장된 스냅샷은 2026-12-02–12-18 사이 11거래일분입니다. 지금은 아래 수동 실행만 됩니다. 다시 모으려면 아래 표의 두 일정을 `on.schedule`에 되돌리면 됩니다(`cron: "17 3-20 * * 1-5"`, `cron: "41 21 * * 1-5"`, 마감 후 점검 회차는 `REQUIRE_LAST_SESSION`도 켜야 합니다).

| 실행 (UTC, 종료 전) | 역할 | 비고 |
| :--- | :--- | :--- |
| 03:17–20:17 매시 | 수집 | 정규장 창(10:00–16:15 ET) 밖이거나 오늘 파일이 이미 good이면 다운로드 없이 종료 |
| 21:41 | 마감 후 점검 | 마지막 거래일 파일이 없으면 실패 처리 → GitHub 실패 메일 (하루 한 번) |

- **왜 매시인가**: GitHub 예약 실행이 실제로는 5.5–10.5시간 늦게 시작합니다(2026-11-19~27 관측). 예전 일정(16:23·19:13 UTC 두 번)은 전부 장 마감 후에 돌아 한 장도 저장하지 못했습니다. 매시 실행하면 지연이 0–12시간 어느 쪽이어도 장중에 몇 번은 걸립니다.
- **저장 판정**: 정규장 창 안, 시세 45분 이내, ATM 근방 양방향 호가 비율 ≥ 5%(장 마감 후 Yahoo가 호가를 지우면 1–2%)를 모두 만족해야 저장합니다. 개장 직후 30분은 지연 호가가 덜 채워져 있어 뺐습니다(11/20 09:46 ET 실행에서 15%).
- **같은 날 교체**: 그날 가장 좋은 스냅샷이 남습니다. 비율 80% 이상(good)이 저장되면 그날은 더 받지 않고, 그 전까지는 비율이 더 높은 스냅샷으로 바꿉니다. good이 아닌 채로 저장하면 실행 요약에 경고가 남습니다.
- 실행 로그에는 ATM 양방향 호가 비율을 |K/S−1| 구간·계약 root(SPX/SPXW)별로 나눠 찍습니다. 80% 기준이 장중 실제 값에 맞는지 이 로그로 확인합니다.
- 수동 실행: GitHub 저장소의 **Actions → option-chain-snapshot → Run workflow**. 장중(10:00–16:15 ET, 겨울 한국 시간 00:00–06:15)에 돌리면 그날 스냅샷을 바로 확보합니다.
- 예약 실행은 기본 브랜치(main)에 워크플로 파일이 있어야 동작합니다. 일반 회차의 다운로드 실패(Yahoo 차단 등)는 경고만 남기고, 놓친 날은 마감 후 점검 회차가 실패 메일로 알립니다.

로컬로 가져오기 (`data_cache/snapshots/`에 풀림, 같은 이름 파일은 덮어씀):
```powershell
git fetch origin data-snapshots
git archive -o data_cache\snapshots.tar origin/data-snapshots snapshots
tar -xf data_cache\snapshots.tar -C data_cache; Remove-Item data_cache\snapshots.tar
```

#### 1회 수동 수집 (로컬)
```powershell
python -m mfin.data.snapshot_collector                 # 결과: data_cache/snapshots/SPX_YYYYMMDD.parquet
python -m mfin.data.snapshot_collector --force         # 판정과 무관하게 저장 (장외 시험용)
python -m mfin.data.snapshot_collector --require-last-session   # 마지막 거래일 파일이 있는지 점검 (없으면 종료코드 1)
```

> [!IMPORTANT]
> 반드시 **장중**에 수집해야 합니다. 장이 끝나면 호가가 갱신되지 않고(주말에는 지워져 마지막 체결가만 남음), 종목마다 시각이 다른 가격이 섞여 내재변동성이 왜곡됩니다.

#### 대안: Windows 작업 스케줄러 (Yahoo가 GitHub 서버를 막을 때)
PC가 켜져 있고 로그인된 상태에서만 동작합니다. 장중이면 어느 시각이든 되므로, PC가 주로 켜져 있는 시간(겨울 한국 시간 23:30–06:00 사이)을 고르면 됩니다. 아래는 한국 시간 00:30(겨울 10:30 ET), 화~토요일 예시입니다(`C:\path\to\project`는 실제 프로젝트 폴더로 바꿉니다).
```powershell
schtasks /Create /TN "mfin_spx_snapshot" /SC WEEKLY /D TUE,WED,THU,FRI,SAT /ST 00:30 /TR "\"C:\path\to\project\.venv\Scripts\python.exe\" -m mfin.data.snapshot_collector"
schtasks /Delete /TN "mfin_spx_snapshot" /F    # 삭제
```

---

### 4. 백테스트 (모듈 D)
설정 파일 하나로 2021–2025 월간 rolling 백테스트를 돌리고 `results/backtest/main/`에 표와 그림을 만듭니다(첫 실행은 2005년부터의 데이터를 내려받습니다).

```powershell
python -m mfin.backtest.rolling --config configs/main.toml
# 일부 전략만
python -m mfin.backtest.rolling --config configs/main.toml --strategies equal_weight,proposed
```

거래비용은 비례비용 5bp에 **체결 방식별 기대 일시충격비용**(다자산 Almgren–Chriss, [costs.py](src/mfin/backtest/costs.py))을 더해 NAV에서 뺍니다. 체결 방식은 `[execution] mode`로 고르며 기본값은 `ac`(AC 최적 스케줄)입니다. 그 밖에 `none`(비례비용만), `immediate`(30분 한 구간에 전량), `twap`이 있습니다. 거래별 비용 내역은 `costs_<전략>.csv`에 남습니다. 리밸런싱은 `[backtest] rebalance = "monthly" | "weekly"`, 임계치 밴드는 `rebalance_threshold`로 바꿉니다.

아래는 2026-11-30 실행 결과입니다(γ=5, 비용 5bp + AC 충격, $1M). $1M에서는 AC 충격비용이 연 0.3bp 미만이라 11-15 결과(비례비용만)와 표시 자리수까지 같습니다.

| 전략 | CAGR | 연변동성 | Sharpe | MDD | 연 회전율 |
|---|---:|---:|---:|---:|---:|
| spy_buyhold | 14.7% | 17.1% | 0.70 | −24.5% | 0.20 |
| equal_weight | 16.2% | 15.0% | 0.86 | −15.1% | 0.57 |
| markowitz | 16.7% | 19.8% | 0.71 | −24.0% | 5.55 |
| merton_hist (EWMA 변동성) | 12.8% | 10.1% | 0.92 | −10.3% | 2.65 |
| proposed (VIX 선도변동성) | 7.7% | 6.7% | 0.65 | −5.9% | 2.17 |

- proposed는 평균 63%를 현금으로 들고 갑니다. merton_hist는 44%입니다.
- 원인은 VIX에 분산위험프리미엄이 들어 있다는 점입니다. 1개월 선도변동성이 평균 19.4%로, 실현변동성 기반 EWMA의 16.1%보다 높습니다.
- 두 전략은 기대수익 모형이 같고 변동성 입력만 다르므로, 이 차이가 곧 변동성 입력의 효과입니다(ablation).
- 공분산이 스칼라배만 다르므로, 예산 제약이 걸리지 않으면 proposed 비중은 merton_hist 비중의 정확히 c_t = (σ_EWMA/σ_VIX)²배입니다(60번 중 59번, 오차 2e−16, c_t 중앙값 0.65).
- c_t가 일정했다면 두 전략의 Sharpe는 같았을 것입니다(VIX의 평균적 과대, 즉 분산위험프리미엄은 투자 비중만 줄이고 Sharpe와는 무관). 따라서 Sharpe 차이는 c_t의 달별 출렁임에서 나오며, 이를 순열(c_t를 달 사이에 섞기 2만 번)로 두 부분으로 나눕니다. 비용 전 월 초과수익 기준입니다.

  | 표본 | Merton-EWMA | 제안 | 산포 효과 | 타이밍 효과 (p) |
  |---|---:|---:|---:|---:|
  | 2021–2025 | 1.17 | 0.83 | −0.13 | −0.21 (0.14) |
  | 2006–2025 | 0.81 | 0.73 | −0.07 | +0.00 (0.49) |

  산포 효과는 c_t가 수익률과 무관하게 출렁여도 생기는 손실로, 대략 SR × E[c]/√E[c²](0.88–0.91배)입니다. 타이밍 손실은 2021–2025에만 있고 유의하지 않습니다. 두 표본에서 일관된 것은 산포 효과입니다. 아래 명령은 캐시의 가격·금리와 저장된 비중으로 이 수치를 계산합니다.
  ```powershell
  python -m mfin.backtest.vol_input            # → results/backtest/main/vol_input.csv, vol_input_summary.csv
  python -m mfin.backtest.vol_input --dir results/backtest/regimes/full_2006_25   # 20년 구간
  ```
- 최종 보고서 4절의 그림(PDF)과 국면별 표는 저장된 결과만 읽어 따로 만듭니다(백테스트 재실행 없음).
  ```powershell
  python -m mfin.backtest.drawdowns        # → results/backtest/drawdowns/ 하락 구간별 손실, 고정 비중 비교(노출 조절·자산 구성 분해), MDD 차이 부트스트랩 (저장된 2006–2025 결과 사용)
  python -m mfin.backtest.report_figures   # → results/backtest/report/ 보고서 그림(PDF)와 vol_weights.csv, regime_table.csv
  ```

#### Ablation: γ, 운용자산 × 체결 방식, 리밸런싱 주기
기준 설정(위 표)에서 한 축씩 바꿔 전략 다섯 개를 모두 다시 돌립니다. 16개 시나리오, 약 1.5분 걸립니다.
```powershell
python -m mfin.backtest.ablation --config configs/main.toml
# 결과: results/backtest/ablation/ summary.csv, gamma.csv/png, cost_aum.csv/png, rebalance.csv
```

- **γ ∈ {2, 5, 10}**: 모든 γ에서 proposed의 Sharpe(0.57 / 0.65 / 0.65)가 merton_hist(0.79 / 0.92 / 0.91)보다 낮습니다. 따라서 내재변동성 입력의 열세는 γ 선택 탓이 아닙니다. 1/N(0.86)을 Sharpe로 넘는 것은 merton_hist(γ ≥ 5)뿐입니다.
- **운용자산 × 체결 방식** (연간 비용손실, bp):

  | 전략 | 운용자산 | none | immediate | twap | ac |
  |---|---|---:|---:|---:|---:|
  | proposed | $1M | 11.7 | 11.8 | 11.7 | 11.7 |
  | proposed | $100M | 11.7 | 17.9 | 12.2 | 12.2 |
  | markowitz | $1M | 32.5 | 33.1 | 32.5 | 32.7 |
  | markowitz | $100M | 32.5 | 100.9 | 37.8 | 38.0 |

  충격비용은 거래액의 제곱에 비례해 운용자산이 클수록 커집니다. 30분 안에 몰아 체결하면 $100M Markowitz의 비용손실이 하루에 나눠 체결할 때의 2.7배입니다. AC는 TWAP보다 기대 충격비용이 조금 크고 그 대신 체결 중 가격위험이 작습니다(평균–분산 최적).
  체결 비용의 평균(`impact_cost`)과 가격위험 페널티(`risk_penalty` = λ·분산)는 선형 충격 모형의 닫힌 해로 계산합니다. 그래서 계획했던 체결 Monte Carlo는 따로 돌리지 않았습니다.
- **리밸런싱 주기**: 주간 리밸런싱은 Merton 전략의 회전율과 비용을 2.5–4.5배로 늘리고 Sharpe를 낮춥니다(merton_hist 0.92 → 0.71, proposed 0.65 → 0.52). 2%p 밴드는 Merton 전략에서는 거의 걸리지 않습니다. 주간 목표 비중 변화가 대개 2%p를 넘기 때문입니다(proposed 회전율 9.87 → 9.81). 밴드 효과는 1/N에서만 보입니다(회전율 0.99 → 0.40).

#### Sharpe 차이 부트스트랩 검정
위 백테스트의 Sharpe 차이가 5년 표본의 우연으로 설명되는지 봅니다. 일간 초과수익을 전략 전체에 대해 같은 날짜 묶음으로 다시 뽑는 정상 부트스트랩(평균 블록 21거래일, 10,000회)을 씁니다. 신뢰구간은 p값과 같은 검정을 뒤집은 기본(basic) 구간이고, 10개 쌍은 Holm 방법으로 다중비교를 보정합니다. Memmel(2003) 해석 표준오차를 대조용으로 함께 냅니다. 약 1분 걸립니다.
```powershell
python -m mfin.backtest.bootstrap --config configs/main.toml
# 결과: results/backtest/bootstrap/ pairs.csv, strategies.csv, block_sensitivity.csv, sharpe_diff.png
```

| 비교 (a − b) | Sharpe 차이 | 95% CI | p (부트스트랩) | p (Holm) | p (Memmel) |
|---|---:|---:|---:|---:|---:|
| proposed − merton_hist | −0.27 | [−0.54, 0.02] | 0.058 | 0.58 | 0.12 |
| proposed − equal_weight | −0.21 | [−0.73, 0.37] | 0.46 | 1.00 | 0.51 |
| proposed − spy_buyhold | −0.04 | [−0.68, 0.62] | 0.90 | 1.00 | 0.90 |
| merton_hist − spy_buyhold | 0.23 | [−0.44, 0.91] | 0.51 | 1.00 | 0.48 |
| proposed_neural − proposed | −0.02 | [−0.12, 0.07] | 0.60 | — | 0.62 |

- 10개 쌍 중 5% 수준에서 유의한 차이는 없습니다. 전략 하나의 Sharpe 구간 폭만 약 ±0.7입니다(예: SPY [−0.10, 1.42]).
- **proposed − merton_hist**는 경계선입니다. 두 전략은 변동성 입력만 다르고 일간 수익률 상관이 높아서(0.93), 차이의 표준오차(0.14)가 다른 쌍보다 훨씬 작습니다. 이 쌍만 사전에 정한 비교로 보면 p = 0.06–0.12(블록 길이와 방법에 따라)로 "약한 증거", 10개 쌍을 함께 보정하면 유의하지 않습니다.
- 평균 블록 길이를 1, 5, 21, 63일로 바꿔도 결론은 같습니다(`block_sensitivity.csv`).
- DeepONet으로 엔진을 대체해도 Sharpe 차이는 −0.02(proposed), −0.02(merton_hist)로 0과 구별되지 않습니다.
- 같은 재표본으로 다시 만든 경로의 MDD 범위(2.5–97.5%)는 proposed [−12.1%, −4.4%], merton_hist [−16.6%, −6.5%], SPY [−38.0%, −12.9%], Markowitz [−40.3%, −12.8%]입니다. proposed의 범위는 SPY·Markowitz와는 겹치지 않지만 merton_hist·1/N과는 겹칩니다. 이 범위는 전략별 주변분포이고 차이의 검정은 아닙니다.

#### 국면별 백테스트 (상승·횡보·하락)
2021–2025는 2022년을 빼면 대부분 상승장입니다. 그래서 SPY의 사후 성과로 국면이 뚜렷한 구간을 국면마다 두 개씩 골라, 기간만 바꾸고 같은 설정(γ=5, $1M, AC 체결, 월간)으로 다시 돌립니다. 구간마다 $1M 현금에서 새로 시작합니다. 2006–2025 전체 구간도 기준으로 함께 돌립니다. 약 30초 걸립니다.
```powershell
python -m mfin.backtest.regimes --config configs/main.toml
python -m mfin.backtest.regimes --config configs/main.toml --windows bear_2008,bear_2022   # 일부 구간만
# 결과: results/backtest/regimes/ windows.csv, summary.csv, pivot_{cagr,sharpe,mdd}.csv,
#       spy_windows.png, nav_grid.png, metrics_by_window.png, 구간별 폴더(<구간 id>/, 메인 백테스트와 같은 형식)
```

국면 판정 규칙(SPY의 CAGR과 MDD)은 다음과 같습니다. 여섯 구간이 모두 이 규칙대로 판정됩니다(`windows.csv`의 `spy_label`).
- 상승: CAGR ≥ +15%, MDD > −10%
- 하락: CAGR ≤ −15%, MDD ≤ −20%
- 횡보: |CAGR| ≤ 5%, MDD > −20%

CAGR / MDD (%):

| 구간 | SPY | 1/N | Markowitz | merton_hist | proposed |
|---|---:|---:|---:|---:|---:|
| 상승 2013-01 ~ 2014-12 | 21.0 / −7.3 | 20.2 / −7.2 | 24.8 / −7.6 | 19.1 / −7.6 | 10.0 / −3.8 |
| 상승 2020-04 ~ 2021-12 | 47.5 / −9.4 | 46.7 / −11.1 | 21.1 / −9.3 | 10.0 / −4.3 | 5.1 / −2.7 |
| 횡보 2011-01 ~ 2011-12 | 0.8 / −18.6 | 2.8 / −17.3 | −7.8 / −27.5 | 2.6 / −10.5 | 0.9 / −5.0 |
| 횡보 2015-01 ~ 2016-06 | 3.4 / −13.0 | 2.5 / −14.4 | −1.9 / −17.8 | 0.7 / −11.8 | −1.3 / −9.9 |
| 하락 2007-11 ~ 2009-02 | −40.5 / −50.0 | −39.7 / −49.7 | −8.1 / −18.2 | −6.6 / −11.3 | −4.7 / −9.1 |
| 하락 2022-01 ~ 2022-12 | −18.8 / −24.5 | 1.9 / −15.1 | 35.8 / −24.0 | 12.6 / −4.7 | 4.7 / −4.7 |
| 전체 2006-02 ~ 2025-12 | 10.8 / −55.2 | 10.0 / −54.5 | 7.1 / −31.8 | 8.2 / −14.1 | 5.5 / −9.9 |

Sharpe:

| 구간 | SPY | 1/N | Markowitz | merton_hist | proposed |
|---|---:|---:|---:|---:|---:|
| 상승 2013–14 | 1.78 | 1.74 | 1.73 | 1.61 | 1.51 |
| 상승 2020–21 | 2.33 | 2.08 | 1.30 | 1.13 | 1.22 |
| 횡보 2011 | 0.15 | 0.23 | −0.17 | 0.29 | 0.20 |
| 횡보 2015–16 | 0.28 | 0.23 | −0.06 | 0.11 | −0.16 |
| 하락 2007–09 | −1.18 | −1.12 | −0.40 | −1.02 | −0.95 |
| 하락 2022 | −0.82 | 0.10 | 1.07 | 1.19 | 0.41 |
| 전체 2006–25 | 0.54 | 0.50 | 0.38 | 0.65 | 0.60 |

![국면별 Sharpe와 MDD](results/backtest/regimes/metrics_by_window.png)

- **하락장**: Merton 두 전략은 평균 현금 비중이 69–82%여서 낙폭이 SPY의 1/5 정도입니다(2008: proposed −9.1% vs SPY −50.0%, 2022: −4.7% vs −24.5%). proposed의 MDD는 일곱 구간 모두에서 다섯 전략 중 가장 작습니다.
- **상승장**: 그 대가로 상승을 놓칩니다. proposed의 평균 현금 비중은 2013–14에 50%, 2020–21에 79%이고, CAGR은 SPY보다 각각 11%p, 42%p 낮습니다. 2020–21은 추정 창(252일)에 코로나 급락이 들어 있어서 두 Merton 전략 모두 현금이 많았습니다(merton_hist 57%).
- **횡보장**: 모든 전략의 Sharpe가 −0.2~0.3이라 우열을 가리기 어렵습니다. 낙폭은 여기서도 Merton 전략이 가장 작습니다.
- **Markowitz**(표본평균 기대수익)는 국면마다 극단을 오갑니다. 2022년에는 XLE에 평균 83%를 실어 +35.8%를 냈고, 2011년에는 XLE 70%로 −7.8%(MDD −27.5%)였습니다.
- **전체 20년**: Sharpe 순서는 merton_hist 0.65 > proposed 0.60 > SPY 0.54 > 1/N 0.50 > Markowitz 0.38입니다. 2021–2025에서는 SPY보다 낮았던 proposed의 Sharpe가 2008년 같은 큰 하락이 들어간 표본에서는 SPY보다 높습니다. proposed − merton_hist 차이(−0.05)도 2021–2025(−0.27)보다 작습니다.
- **한계**: 구간이 12–24개월이라 구간별 Sharpe의 표본 오차가 큽니다(5년 표본에서도 전략 하나의 95% 구간이 약 ±0.7이었습니다). 순위보다 국면에 따른 경향으로 읽어야 합니다. VIX 기간구조는 ^VIX3M이 2006-07, ^VIX6M이 2008-01, ^VIX9D가 2011-01부터 있습니다. 그래서 proposed의 선도변동성 마디는 2008년 이전 1–2개, 2008–2010년 3개, 2011년부터 4개입니다. 구간은 사후적으로 골랐지만 전략은 리밸런싱 때 t−1까지의 데이터만 씁니다.

#### 모의운용 (Alpaca Paper)
추천 엔진의 목표 비중을 Alpaca Paper 계좌에 하루 한 번 반영합니다. 기본 실행 경로는 GitHub Actions [paper_trade.yml](.github/workflows/paper_trade.yml)이고, 외부 스케줄러(cron-job.org)가 10:35 ET에 workflow_dispatch로 깨웁니다. 기록은 **`paper-trading` 브랜치** `paper/` 폴더(decisions.csv, orders.csv, equity.csv)에 쌓입니다. 운용은 2026-12-18(ET)에 끝났습니다. 코드에는 종료일이 없어서, 외부 스케줄러가 깨우면 다시 주문합니다.

```powershell
pip install -e ".[live]"                                          # alpaca-py
python -m mfin.live.paper_trader --dry-run                        # 주문 없이 계산·기록만 (results/paper/)
python -m mfin.live.paper_trader                                  # 실제 Paper 주문
git fetch origin paper-trading
python -m mfin.live.paper_compare --ref origin/paper-trading      # 규칙별 사후 비교 (results/paper_compare/)
```

- 키: 환경변수 `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` (로컬은 프로젝트 루트 `.env`, Actions는 저장소 Secrets). 코드는 paper 엔드포인트만 씁니다.
- 절차: 장이 열려 있고 오늘 실행 기록이 없을 때만 동작합니다. 변동성은 SPX 옵션체인 → VIX → EWMA 순으로 정하고, 백테스트 proposed(VIX)가 냈을 비중도 `w_vix_*` 열에 함께 남깁니다.
- 리밸런싱: max |목표 − 현재| > 2%p이면 모든 자산을 목표로 맞춥니다. 매도(수량) → 매수(금액) 순으로 10분 간격 3분할하고, 매수는 계좌 현금을 넘지 않게 줄입니다.
- 슬리피지: 결정 시점 IEX 최근 체결가 대비 체결가 (bp, + = 불리).
- 사후 비교: 매일 기록된 목표 비중에 리밸런싱 기준만 바꿔(2%p, 1%p, 0.5%p, 매일) 비용 0·실측 슬리피지·백테스트 비용으로 다시 계산하고, 실제 계좌·SPY와 나란히 둡니다. 결정 시각 가격은 yfinance 1분봉(약 30일만 제공)이라 `prices.csv`에 저장해 두고 다시 씁니다.

**운용 결과** (2026-12-07 ~ 12-18 ET 10거래일. 첫 결정 시각의 계좌 평가액에서 12/18 종가까지, `results/paper_compare/`)

| 항목 | 값 |
|---|---:|
| 실제 계좌 수익률 | −1.32% |
| 같은 목표 비중, 2%p 규칙 시뮬레이션 (비용 0 / 실측 슬리피지 0.53bp / 백테스트 5bp) | −1.35% / −1.36% / −1.43% |
| 같은 목표 비중, 매일 리밸런싱 시뮬레이션 (비용 0) | −1.36% |
| SPY 보유 | +0.53% |
| 리밸런싱한 날 (2%p 규칙, 첫날 매수 포함) | 10일 중 8일 |
| 주문 / 체결 | 87건 / 84건 |
| 도착가 대비 실행 손실 (+ = 불리) | −3.0bp = 분할 대기 −3.5bp + 체결 +0.5bp |
| 체결 지연 (중앙값 / 최대) | 2.0초 / 9.0초 |

- 운용 기간이 2주라 성과 비교가 아니라 시스템 실증으로 봅니다. 목표 비중 계산, 임계치 판단, 분할 주문, 기록, 사후 비교가 10거래일 동안 끊기지 않고 돌았습니다.
- 실제 계좌는 같은 규칙의 비용 0 시뮬레이션보다 0.03%p(약 $320) 높습니다. 분할 체결 동안의 가격 변화, 체결가 차이, 가격 출처 차이를 합친 값입니다.
- 임계치 1%p는 2%p와, 0.5%p는 매일 리밸런싱과 결과가 같았습니다.
- 실측 슬리피지(금액 가중 0.53bp)는 백테스트의 비례비용 가정 5bp의 약 1/10입니다. 다만 Alpaca Paper는 시장충격과 지연에 따른 슬리피지를 반영하지 않으므로 실제 비용은 이보다 클 수 있습니다.

### 5. 오늘 기준 추천 (모듈 C)
```powershell
python -m mfin.portfolio.engine --gamma 5 --aum 1e6               # SPX 옵션체인 -> VIX -> EWMA 순으로 변동성 결정
python -m mfin.portfolio.engine --gamma 5 --aum 1e6 --put-hedge   # 보호적 풋 비용 포함
```
출력은 목표 비중(현금 포함)과 무제약 Merton 비중, 위험 리포트(변동성, 1일 VaR/CVaR, SPX skew), 30분 단위 체결 스케줄입니다.

### 6. 모듈 B 실험
```powershell
# 엔진: Riccati 차원 확장, FDM 수렴, Merton γ 비교 (1분 이내)
python -m mfin.experiments.module_b --riccati --fdm --merton
# 결과: results/module_b/ (riccati_scaling.csv, fdm_convergence.csv/png, merton_gamma.csv, riccati_trajectories.png)

# 엔진 검증: 2021-2025 실제 상태 360개에서 QP의 KKT 잔차·풀이 시간, 한 시점(2025-12-31)의 추천 전체
python -m mfin.experiments.module_b --qp-real --example
# 결과: qp_real_states.csv, qp_real_summary.csv, example_summary.csv(비중·위험 보고·AC 대 TWAP 비용), example_schedule.csv

# [연구] B2 PINN 차원 확장: n = 1, 2, 3, 5, 10 × seed 3개 (CPU 약 70분)
python -m mfin.experiments.module_b --pinn
python -m mfin.experiments.module_b --pinn --fast --seeds 1          # 반복 수를 줄인 빠른 확인 (약 3분)
python -m mfin.experiments.module_b --pinn --gate linear --seeds 1   # 기준해 없는 형태 ablation (약 25분)
# 결과: pinn_scaling.csv/png, pinn_trajectory.png, pinn_history.csv (ablation은 _linear 접미사)

# [연구] B1 PI-DeepONet: 학습(약 20분, 저장된 모델이 있으면 건너뜀)·평가·백테스트 비교
python -m mfin.experiments.module_b --deeponet
python -m mfin.experiments.module_b --deeponet --retrain   # 다시 학습
# 결과: deeponet_model.pt(추천 엔진 solver="neural"이 읽음), deeponet_summary.csv, deeponet_real.csv,
#       deeponet_operator_real.csv, deeponet_training.png, deeponet_backtest.png, deeponet_backtest_*.csv
```

**B2 PINN 결과** (2026-11-19, Riccati 닫힌 해 대비 상대 L2 오차, seed 3개 중앙값. 통과 기준은 ν·h(0) 모두 1% 미만)

| 자산 수 n | PINN ν 오차 | PINN h(0) 오차 | 학습 시간 | 기준해 없는 PINN ν / h(0) (seed 0) | FDM N=201 ν / h(0) (계산 시간) | 격자 메모리 (축당 50점, 시간 단면 1개) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.023% | 0.071% | 251 s | 0.12% / 0.10% | 0.60% / 1.91% (0.03 s) | 400 B |
| 2 | 0.018% | 0.044% | 261 s | 0.39% / 0.41% | 0.74% / 2.24% (0.9 s) | 20 KB |
| 3 | 0.042% | 0.053% | 253 s | 0.99% / 0.73% | — | 1 MB |
| 5 | 0.059% | 0.076% | 271 s | **1.20%** / 0.77% | — | 2.5 GB |
| 10 | 0.22% | 0.17% | 278 s | **5.37%** / 3.46% | — | 7.8 × 10¹⁷ B |

- ν는 최적 매매 속도, h(0)는 t=0의 최소 집행비용입니다. 시험점은 시간 단면 t ∈ {0, 0.25, 0.5, 0.75, 0.9}에서 상자 안 균일점 2000개와 정답 궤적 위의 점입니다.
- **기준해 + 보정** 형태는 n=10까지 seed 3개 모두 통과했습니다. 학습 시간(4–5분)과 메모리(약 45 MB)가 n에 거의 무관합니다.
- 기준해를 빼면 ν 오차가 5–24배 커지고 n=5부터 기준을 넘습니다. 만기 직전 경계층을 기준해가 흡수한다는 설계 의도가 확인됩니다.
- PINN 정책으로 실제 집행한 궤적의 오차는 n=10에서 0.2%, 초과 비용은 0.001% 수준입니다.
- 낮은 차원에서는 엔진이 압도적입니다. FDM은 수백–수천 배 빠르고, Richardson 외삽(101, 201)을 하면 h(0) 오차가 0.019%/0.014%로 PINN보다 작습니다. 그래서 **서비스 경로는 엔진을 유지**합니다. PINN의 강점은 격자 없이 n=10에서도 같은 비용으로 1% 미만을 낸다는 점입니다.
- FDM의 궤적 오차(n=1에서 20%, CSV `traj_err`)는 1차 풍상 스킴의 성질입니다. 원점 근처 기울기에 격자 간격 수준의 치우침이 남아, 크기가 격자 1–2칸인 작은 주문에서 상대오차가 커집니다(N=201: q=0.01에서 정책 오차 82%, q=0.2에서 4%).

![B2 PINN 차원 확장](results/module_b/pinn_scaling.png)

**B1 PI-DeepONet 결과** (2026-11-30)

방법은 다음과 같습니다.
- CRRA 동차성으로 V = e^{(1−γ)x}/(1−γ)·exp((1−γ)φ(t;u))를 대입하면 HJB가 φ_t + r + max_π H(π;t) = 0이 되고 x가 사라집니다. 그래서 trunk 입력은 t 하나입니다.
- 정책 헤드(softmax, 마지막 원소가 현금이라 제약이 자동으로 성립)는 해밀토니안 H = πᵀm − γ/2 πᵀΣπ를 최대화하고, 가치 헤드는 HJB 잔차로 학습합니다. QP 해(라벨)는 쓰지 않습니다.
- branch 입력은 u의 센서 표현 38차원에 닫힌 형태 특성 20개를 더한 것입니다. 특성은 p_∞ = C⁻¹(μ_∞−r)/γ, p₀ = C⁻¹(μ₀−μ_∞)/γ, 1/σ_k²입니다.
- 학습 입력 함수는 2006–2020년 월초 시장 상태 358개를 섞고 잡음을 더해 만듭니다.
- 서비스 경로는 엔진과 같은 구간 평균 계수를 상수 함수로 넣고 t=0에서 평가합니다. 입력이 학습 분포 밖이면 QP로 대체합니다.

| 평가 | 비중 L1 평균 (p95) | 현금 비중 오차 | 효용 손실 (연) |
|---|---:|---:|---:|
| 합성 함수 2,000개 (학습 분포, 새 난수) | 0.066 (0.18) | 2.2%p | 1.8 bp |
| 2021–2025 실제 상태, 1개월 구간 정책, γ=2 | 0.119 (0.27) | 2.2%p | 4.5 bp |
| 〃 γ=5 | 0.071 (0.17) | 2.7%p | 3.1 bp |
| 〃 γ=10 | 0.039 (0.09) | 1.4%p | 2.0 bp |

- **가치함수**: φ(0)의 절대오차 평균은 6.9×10⁻⁴입니다(연 성장률 단위).
- **분포 밖 대체**: 2021–2025 상태의 6.7%(4개 날짜)가 학습 범위를 벗어나 QP로 대체됐습니다.
- **추론 시간**: QP는 건당 0.62 ms입니다. DeepONet은 한 건씩이면 2.6 ms(입력 구성·분포 판정 포함)로 오히려 느리고, 1,000건을 배치로 처리하면 건당 0.024 ms로 QP의 1/26입니다.
- **백테스트**: 같은 추정치에서 비중 계산만 바꿨고, 리밸런싱 60회입니다.
  - merton_hist: Sharpe 0.921 → 0.906, CAGR 12.8% → 12.4%
  - proposed: Sharpe 0.652 → 0.628, CAGR 7.7% → 7.5%
  - 리밸런싱마다 비중 L1 평균은 각각 0.086, 0.047입니다.
- **계획서의 비중 L1 < 1e-2 기준은 달성하지 못했습니다.** L1 < 1e-2인 합성 표본은 6%뿐입니다.
  - 원인은 문제의 조건수입니다. 섹터 간 상관이 높아 C의 작은 고유값 방향(상관된 섹터끼리 맞바꾸는 방향)에서는 효용 손실이 ½γσ²λ_min‖δπ‖²로 작습니다. 그래서 학습 신호가 약하고, 같은 이유로 최적 비중 자체가 기대수익에 민감합니다.
  - 그 결과 효용 기준으로는 최적에 가깝지만(연 2–5bp), 비중은 그 방향으로 흩어집니다.
  - L-BFGS 미세조정은 고정 표본에 과적합해 오히려 나빠져서 쓰지 않습니다.
  - 닫힌 형태 특성은 학습 분포 안에서는 차이가 없었지만, 2021–2025에서는 L1을 0.149에서 0.120으로 줄였습니다(각 2,500단계 비교).
- 서비스 경로는 엔진 QP를 유지합니다.

![B1 PI-DeepONet 백테스트](results/module_b/deeponet_backtest.png)

### 7. 결과 확인 앱 (Streamlit)
추천 결과와 그 근거, 백테스트 결과를 브라우저에서 봅니다. 처음 한 번 `pip install -e ".[app]"`이 필요합니다.
```powershell
python -m mfin.app                          # http://localhost:8501 이 열립니다 (종료: Ctrl+C)
python -m mfin.app --server.port 8502       # 다른 포트
```

| 탭 | 내용 |
| :--- | :--- |
| **오늘의 추천** | 해석 문장(현금이 남는 이유, 0%인 자산의 이유 등), 주식·현금 비중, 기대 초과수익, 변동성, 사전 Sharpe, 1일 VaR/CVaR, β, 목표 비중·위험기여도 그림과 표 |
| **추천 근거** | ① 기대수익 분해(무위험 r + CAPM β·ERP + 모멘텀 view) ② 내재변동성 기간구조 vs SPY 실현변동성 ③ Ledoit–Wolf 상관행렬 ④ 무제약 Merton 해 vs 롱온리 해, KKT 검증 |
| **백테스트 비교** | 성과표, 누적 수익(로그축)·낙폭, 전략별 월별 비중, 제안 모델 vs Merton(과거 변동성)의 현금 비중·σ_fwd 비교 |

- 사이드바의 γ, 보유기간, 변동성 출처(옵션체인/VIX), 보호적 풋 설정을 바꾸면 앞의 두 탭이 바로 다시 계산됩니다(QP 1ms 미만).
- 시장 데이터는 앱 안에서 1시간 캐시합니다. 앞의 두 탭은 네트워크가 필요하고, 백테스트 탭은 `results/backtest/` 아래 저장된 결과만 읽습니다. 백테스트를 다시 돌리면 새 결과를 자동으로 읽습니다.
- 주문 수량과 체결 스케줄은 앱에 없으며 CLI(5절)로 봅니다.

---

## 🔬 모듈 A 핵심 수학적 설계 (보고서 요약)

본 프로젝트는 전통적인 캘리브레이션 방식(Brent 역산)과 현대 딥러닝 기반 역문제 해결(Inverse PINN)을 유기적으로 비교·연계하도록 정밀하게 설계되었습니다.

### 1. 무차원 좌표 변환 (Dimensionless PDE)
블랙-숄즈 방정식을 선도가격 $F$와 행사가격 $K$에 대해 무차원화하여 금리 $r$와 배당수익률 $q$를 선도가격 $F$에 완전히 흡수시킵니다.
- **좌표 정의**: $x = \frac{F}{K}$, $\quad v(\tau, x) = \frac{e^{r\tau} V(\tau, K)}{K}$
- **단순화된 PDE**:
  $$v_\tau = \frac{1}{2} \sigma^2 x^2 v_{xx}$$
- **시장 데이터 전처리**: 각 만기별로 풋-콜 패리티(Put-Call Parity) 회귀분석 $C - P = D(F - K)$을 수행하여 할인계수 $D = e^{-r\tau}$와 무편향 선도가격 $F$를 시장 데이터로부터 직접 추정합니다.

---

### 2. 특이점 분리 기법 (Singularity Separation via Bachelier Base)
- **문제점**: 만기 시점 payoff $\max(x-1, 0)$의 $x=1$ 지점에서 나타나는 꺾임(불연속 1계 도함수)은 매끄러운 활성화 함수($\tanh$)를 사용하는 신경망으로 근사하기 어렵습니다. 이를 소프트 페널티로 강제하면 $\sigma$가 약 22% 과소추정되는 현상이 발생합니다.
- **해결책**: 초기조건을 완벽히 만족하는 해석적 기저해(Bachelier 가격 $\Phi$)를 분리하고, 신경망 $N_\theta$은 부드러운 잔차 보정분만 학습하도록 분해합니다.
  $$v(\tau, x; \sigma) = \Phi(\tau, x; \sigma) + \text{scale} \cdot s \cdot N_\theta(s, x) \quad \left(s = \sqrt{\tau}\right)$$
  - $\tau=0$ ($s=0$)일 때 $v(0, x) = \Phi(0, x) = \max(x-1, 0)$이 항등적으로 성립하여 **초기조건 오차가 0으로 보장**됩니다.

---

### 3. 확산 길이 적응형 영역 스케일링 (Adaptive Domain Scaling)
- 고정된 공간 영역 $[0, 3]$을 사용할 경우, 단기 만기($T=0.1$)에서 옵션 가격 변화 구간이 극단적으로 좁아져 콜로케이션 포인트가 낭비되고 수렴이 저하됩니다.
- 본 구현에서는 확산 길이에 비례하도록 만기별 계산 영역을 동적으로 설정합니다.
  $$x \in \left[ \max(0.1,\, 1 - 6\sigma_0\sqrt{T}),\; 1 + 6\sigma_0\sqrt{T} \right]$$

---

### 4. 선도변동성 곡선 도출 및 HJB 연계
- 각 만기별 내재변동성 $\sigma(T)$로부터 총분산 $w(T) = T \sigma^2(T)$을 계산하고, 캘린더 차익거래가 없도록 단조 증가성($w' \ge 0$)을 보정한 뒤 구간별 기울기로부터 순간 선도변동성 곡선 $\sigma_{\text{fwd}}(t)$를 추출합니다.
- 추출된 곡선은 HJB 최적제어 모듈(모듈 B)의 입력 벡터 $u(t)$로 전달되어 시점별 최적 자산배분 비중을 결정합니다.

---

### 5. 손실 가중치: PDE 우선 ($w_{\text{data}} = 0.1$)
- **문제점**: 실데이터(2026-11-06 SPX)에서 PINN의 $\sigma$가 같은 시세에 대한 해석식 최소제곱 $\sigma$보다 최대 3.6 vol pt 높게 나왔습니다. 합성 실험으로 원인을 분리한 결과, 잡음보다는 **smile**이 주원인이었습니다(smile만 넣어도 +0.6 ~ +2.8 vol pt). 상수 $\sigma$ 모형으로 설명할 수 없는 skew를 신경망이 만기 근처에서 PDE를 어기며 맞추느라 $\sigma$가 위로 치우친 것입니다.
- **해결책**: 데이터 가중치를 PDE 가중치보다 작게 둡니다($w_{\text{pde}} = 1,\ w_{\text{data}} = 0.1$). 그러면 PINN은 "블랙-숄즈 해 중에서 데이터에 가장 가까운 해"를 찾게 되어, 잡음+smile 시나리오에서 제약 최소제곱과 0.1 vol pt 이내로 일치합니다.
- **재현**: `python -m mfin.experiments.module_a_robustness --phase diagnose` / `--phase weights` → `results/module_a/robustness/` (자세한 표는 설계대안.md D14)

---

## 🧮 모듈 B·C 핵심 설계 (보고서 요약)

### 1. Merton HJB: 정확한 제약 QP
- 공분산은 $\Sigma(t) = \sigma_{\text{fwd}}^2(t)\,C$, $C = \mathrm{diag}(s)\,R\,\mathrm{diag}(s)$로 둡니다. 시간 의존성은 모듈 A의 선도분산 하나뿐입니다.
- 계수가 결정적이면 각 시점의 QP $\max_{\pi \ge 0,\ \mathbf 1^\top\pi \le 1}\ \pi^\top m - \tfrac{\gamma}{2}\pi^\top\Sigma\pi$가 HJB의 정확한 해입니다.
- QP는 cvxpy 없이 정확하게 풉니다.
  - 예산 승수를 고정하면 NNLS(Lawson–Hanson)가 됩니다.
  - 승수는 brentq로 찾고, 자유 집합에서 KKT 등식계로 다듬습니다.
  - 무작위 200건 시험에서 KKT 잔차 ≤ 1e-10입니다. 2021–2025 실제 상태 360건에서는 KKT 잔차가 최대 6e-17, 풀이 시간이 중앙값 0.62ms(p95 1.5ms)입니다(`results/module_b/qp_real_summary.csv`).
- **구간 정책**: 비중을 한 달 동안 고정하면 구간 평균 $\bar m,\ \bar\Sigma$로 푼 QP가 그 구간의 정확한 최적해입니다. log 부가 정규분포라 CRRA 기대효용이 $\exp\big((1-\gamma)\Delta[\bar r + \pi^\top\bar m - \tfrac{\gamma}{2}\pi^\top\bar\Sigma\pi]\big)$에 비례하기 때문입니다.

### 2. 다자산 Almgren–Chriss: 행렬 Riccati와 닫힌 해
- $A' = A\Lambda^{-1}A - \phi\Sigma$, 최적 매매 속도 $\nu^* = \Lambda^{-1}A(t)q$, 주문 부호는 $q_0 = (\pi_{\text{cur}} - \pi^*)W/S$(양수 = 매도)입니다.
- 닫힌 해: $\phi\Lambda^{-1/2}\Sigma\Lambda^{-1/2} = U\,\mathrm{diag}(\kappa_i^2)\,U^\top$로 분해하면 $A = \Lambda^{1/2}U\,\mathrm{diag}(\kappa_i\coth\kappa_i\tau)\,U^\top\Lambda^{1/2}$입니다. n=10까지 ODE와 1e-11 이내로 일치합니다.
- **FDM 교차검증 (n=1, 2)**: 차원별 Godunov 풍상 스킴을 씁니다. 단조라서 점성해로 수렴하지만 1차 정확도라, n=2 101² 격자에서 오차가 6%입니다. Richardson 외삽을 하면 0.04%까지 내려갑니다. 격자 수는 $N^n$으로 늘어나므로 n≥3은 아래 3절의 PINN으로 다룹니다(축당 50점만 써도 n=5에서 시간 단면 하나에 2.5 GB).

### 3. [연구] B2 PINN 차원 확장 (n = 1 → 10)
- 2절의 가치함수 $h = -q^\top A(t)q$가 만족하는 HJB $\ \partial_t h - \phi q^\top\Sigma q + \tfrac14\nabla h^\top\Lambda^{-1}\nabla h = 0$, $h(T,q) = -q^\top A_T q$ ($A_T = 10\Lambda$)를 신경망으로 풉니다. 정책은 $\nu^* = -\tfrac12\Lambda^{-1}\nabla h$입니다. 닫힌 해가 n과 무관하게 정확하므로 11차원에서도 오차를 정확히 잴 수 있습니다.
- **기준해 + 보정**: $\tau = T - t$에 대해
  $$h_\theta(t,q) = -\frac{q^\top\Lambda q}{\tau + 1/\alpha} + S(\tau)\,\frac{\tau}{T}\,N_\theta(t,q), \qquad S(\tau) = \frac{\mathbb E_{\text{box}}[q^\top\Lambda q]}{\tau + 1/\alpha}$$
  - 첫 항은 위험 벌점이 없는($\phi = 0$) 문제의 정확해(TWAP + 종단 벌점)입니다. $\tau = 0$에서 종단조건이 정확히 성립하고, 만기 직전 $A$가 $10\Lambda$에서 급변하는 경계층을 신경망이 배우지 않아도 됩니다(모듈 A의 Bachelier 기준해와 같은 발상).
  - 신경망 $N_\theta$(64×4 MLP)는 위험 벌점이 만드는 보정만 배웁니다. 해가 2차식이라는 구조는 넣지 않습니다.
- **손실과 표본**: 잔차를 $S(\tau)/T$로 나눠 차원·시점별 크기를 맞춥니다. 콜로케이션 4096점 중 절반은 상자 균일, 절반은 원점 쪽 반경 표본입니다(10차원 상자 균일은 원점 근처를 비웁니다). 시간은 절반을 만기 근처에 모읍니다. Adam 5000회(500회마다 재추출) 후 L-BFGS 1500회를 돌립니다.
- **결과**: n=10까지 ν·h(0) 오차 0.25% 미만, 학습 4–5분. 표는 [6. 모듈 B 실험](#6-모듈-b-실험)에 있습니다.

### 4. 추천 엔진 입력
- **R**: Ledoit–Wolf 상수상관 축소
- **s**: 63일 EWMA 변동성 비율
- **μ**: CAPM 균형수익률에 Grinold 모멘텀 view($IC\cdot\omega\cdot z\cdot\sqrt{12}$)를 더하고, 반감기 6개월로 감쇠
- **체결**: 충격 $\Lambda_{ii} = \eta\sigma_{i,d}S_i/\text{ADV}_i$, 위험회피 $\phi = \gamma/(2W)$

---

## ⚠️ 알려진 제약 및 엔지니어링 고려사항

| 범주 | 항목 | 내용 및 처리 방안 |
| :--- | :--- | :--- |
| **데이터 API** | `yfinance` 비공식성 | 스크래핑 차단 대비 `data_cache/` 영구 캐시 계층 및 Exponential Backoff 재시도 로직 구현 |
| **호가 정제** | 장외 호가 스프레드 | Bid/Ask가 0인 비유동성 시간대에는 3영업일 이내 최신 체결가(`last`)를 대체 사용 (`price_source="last"`) |
| **만기 결제** | AM / PM 결제 혼재 | 동일 만기에 SPX(오전 결제)와 SPXW(오후 결제)가 공존하는 경우 유동성(종목 수)이 풍부한 체인을 자동 선택 |
| **Smile 왜곡** | 상수 $\sigma$ 모형의 한계 | 블랙-숄즈 모형은 Volatility Smile을 설명할 수 없으므로, ATM 근방 $\lvert\ln(K/F)\rvert \le \text{clip}(0.5\sigma_{\text{ATM}}\sqrt{T}, 0.02, 0.1)$ 옵션만 엄선하여 적합 |
| **VIX 특성** | 스왑 변동성 괴리 | VIX는 옵션 포트폴리오(분산스왑) 기반이므로 순수 ATM 블랙-숄즈 변동성과 차이가 존재 (백테스트 대리변수로만 활용) |
| **VIX 기간구조** | ^VIX1Y 데이터 없음 | yfinance에 ^VIX1Y 이력이 없어 9일·30일·3개월·6개월 네 만기를 씁니다(6개월 이후는 평탄 외삽). 월간 QP는 30일 마디까지만 쓰므로 백테스트에는 영향이 없습니다 |
| **백테스트** | 비중 표류 · 수정주가 | 구간 QP는 구간 내 고정 비중의 최적해이고, 실제로는 매수 후 보유라 비중이 표류합니다(O(Δσ²) 근사). 수정종가 기준이라 주식 수는 실제와 몇 % 다릅니다 |
| **하드웨어** | CPU 연산 환경 | GPU 없이 CPU로 L-BFGS를 훈련하므로 만기 1개당 약 2~4분의 계산 시간이 소요됨 |

---

## 📚 관련 문서
- [구현방안.md](구현방안.md): 세부 수식 유도, 클래스 다이어그램, 10~13주차 주차별 개발 마일스톤
- [설계대안.md](설계대안.md): Dupire 국소변동성 제외 이유, FDM+QP를 기준 엔진으로 채택한 근거
