# Greenhouse Conformal Comparison

[English](README.md) | **한국어**

**Conformal Prediction under Greenhouse Operational Changes: A Comparative Study of Interval Calibration**의 연구 코드 저장소입니다.

**SeungMin Lee · YiNa Jeong**

[코드 아카이브](https://doi.org/10.5281/zenodo.23754280) · [데이터 아카이브](https://doi.org/10.5281/zenodo.23754795) · [실험 실행 안내](experiments/README.ko.md) · [라이선스](LICENSE)

## 연구 소개

온실의 난방과 환기 설정이 바뀌면 예측 모델의 오차 분포도 달라집니다. 예측 구간은 이러한 변화에 대응해야 하지만, 새로운 오차는 예측한 시간이 지난 뒤에야 확인됩니다.

본 연구는 LightGBM과 GRU를 고정한 상태에서 **향후 1시간의 최고 기온과 최고 상대습도**를 예측하고, 여섯 가지 등각 예측 기반 보정 기법을 비교합니다. 제어 설정 변경 직후와 이후 기간에 각 기법이 실제값을 얼마나 잘 포함하고 얼마나 좁은 구간을 제공하는지 평가합니다. 또한 대칭 구간과 비대칭 구간을 적용했을 때 방법 간 성능 차이가 어떻게 달라지는지 비교합니다.

## 연구 구성

| 항목 | 설정 |
|---|---|
| 기반 예측기 | LightGBM과 GRU, 평가 기간에는 고정 |
| 보정 기법 | SWCP, ACI, 시간 감쇠 가중 CP, DtACI, ResCP, SPCI |
| 입력 | 10분 간격으로 관측한 아홉 변수의 최근 여섯 시점 |
| 예측 대상 | 향후 1시간의 최고 기온과 최고 상대습도 |
| 오차 확인 시점 | 예측 발행 후 60분 |
| 실측 자료 | 한국 파프리카 온실과 네덜란드 오이 온실 |
| 시뮬레이션 | GreenLight-Gym, 2010년 학습과 설정 선정, 2011년과 2012년 평가 |
| 제어 변경 | 기본 방향 36개와 반대 방향 36개, 총 72개 조건을 설정 유지 조건과 비교 |
| 주요 평가 기간 | 설정 변경 직후 7일과 이후 21일 |
| 주요 평가 지표 | 경험적 포함률, 구간 폭, 구간 점수 |

구간 형태 비교에는 SWCP-sym, ResCP-sym, 시간 감쇠 가중 CP-asym, ACI-asym을 사용합니다. 반대 방향 변경 비교에도 ACI-asym을 포함합니다. 부록에서는 잔차 버퍼 크기, 변경 후 초기 누적 평가 구간, 기반 예측기별 결과를 다룹니다.

실험별 범위와 대응하는 논문 표는 [paper_scope.json](experiments/paper_scope.json)에 정리했습니다. 재현에 필요한 학습 및 검증 자료와 저장된 모델도 포함합니다.

## 시작하기

### 1. 저장소 내려받기

```bash
git clone --recurse-submodules https://github.com/lsngmin/greenhouse-conformal-comparison.git
cd greenhouse-conformal-comparison
```

서브모듈에는 실험 코드에서 사용하는 ResCP와 GreenLight-Gym의 버전이 고정되어 있습니다.

### 2. 실행 환경 준비

환경 파일에는 실험에 사용한 Linux Conda 환경에서 미사용 xLSTM 패키지를 제외한 구성이 기록되어 있습니다. 예측과 보정에는 `rescp`를, 시뮬레이션 궤적 생성에는 `glgym`을 사용합니다.

```bash
conda env create -f environment_rescp.yml
conda activate rescp
```

시뮬레이션을 실행할 때는 다음 환경을 사용합니다.

```bash
conda env create -f environment_glgym.yml
conda activate glgym
```

### 3. 데이터 준비

[데이터 아카이브](https://doi.org/10.5281/zenodo.23754795)의 `greenhouse_conformal_data_v2.zip`을 사용합니다. 이 DOI는 여러 버전을 함께 가리킵니다. 해당 ZIP이 목록에 없다면 현재 코드에 맞는 데이터 버전이 아직 게시되지 않은 상태입니다.

ZIP을 푼 뒤 생성된 `data_archive` 폴더의 경로를 지정합니다.

```bash
export RESCP_DATA_ROOT=/absolute/path/to/data_archive
```

데이터 패키지에는 전처리한 입력 자료, 점 예측값, 예측 구간, 시뮬레이션 궤적, 결과 CSV와 논문 그림이 포함됩니다. 저장된 점 예측값을 사용하면 기반 예측기를 다시 학습하지 않고 보정 실험을 실행할 수 있습니다.

### 4. 저장된 결과 확인

```bash
conda activate rescp
python experiments/verify_scope.py
python experiments/verify_release.py
```

검증 스크립트는 **표 7–10과 16–18의 수치 904개**를 저장된 CSV와 대조하고, 그림 파일 6개의 해시를 확인합니다. 논문의 모든 표를 독립적으로 재계산하는 스크립트는 아닙니다.

보정 실험, 시뮬레이션 실행 파일과 동작 검증 방법은 [실험 실행 안내](experiments/README.ko.md)에 정리했습니다. 실험 결과는 `RESCP_DATA_ROOT` 아래에 저장되므로 내려받은 결과를 보존하려면 데이터 폴더를 복사해 사용하세요.

## 저장소 구성

| 경로 | 내용 |
|---|---|
| `preprocess/` | 실측 자료 전처리와 예측 목표 생성 |
| `experiments/forecasting/` | 기반 예측기 학습과 불러오기 |
| `experiments/base/` | 오차 확인 지연을 반영한 보정, 짝지은 시뮬레이션, 평가와 동작 검증 |
| `experiments/phase2_mod3/` | 실측 자료와 기본 방향 변경 조건의 SPCI 실험 |
| `experiments/phase2_mod6/` | 대칭 구간과 비대칭 구간 비교 |
| `experiments/phase2_mod11/` | 민감도 분석 코드 |
| `experiments/phase3_mod12/` | 반대 방향 변경 시뮬레이션과 평가 |
| `experiments/extra/` | SPCI와 ACI-asym 추가 분석 |
| `experiments/figures/` | 참고용 그래프 작성 코드 |
| `experiments/simulation/`, `simulation/configs/` | 시뮬레이션 보조 함수와 설정 |
| `third_party/` | 버전이 고정된 외부 코드 |

최종 논문 그림은 데이터 패키지의 `figures/lee1.pdf`부터 `lee6.pdf`까지입니다. 그림 작성 코드와 저장된 결과의 범위는 [실험 실행 안내](experiments/README.ko.md)에 설명했습니다.

## 원자료

- **한국:** [Mendeley Data](https://doi.org/10.17632/mwg293k2r9.2)의 파프리카 온실 실측 자료입니다. 외기온, 외부 상대습도와 풍속은 기상청 ASOS 인제 지점 211의 관측 시각에 맞추었습니다.
- **네덜란드:** [Autonomous Greenhouse Challenge](https://doi.org/10.4121/uuid:e4987a7b-04dd-4c89-9b18-883aad30ba9a)의 Reference 구획에서 수집한 오이 온실 실측 자료입니다.
- **시뮬레이션:** 암스테르담 기상자료를 입력한 [GreenLight-Gym](https://github.com/BartvLaatum/GreenLight-Gym2)입니다.

## 인용

이 저장소를 사용한 연구에서는 관련 논문과 실제로 사용한 코드 및 데이터 아카이브 버전을 인용해 주세요. 저자와 소프트웨어 인용 정보는 [CITATION.cff](CITATION.cff)에 있습니다. 사용한 원자료와 보정 기법의 원논문도 함께 인용해 주세요.

## 라이선스

연구 코드는 **AGPL-3.0-or-later**로 배포합니다. 자세한 조건은 [LICENSE](LICENSE)에 있습니다. ResCP는 원래의 MIT 라이선스를, GreenLight-Gym은 AGPL-3.0-or-later 라이선스를 유지합니다. 외부 소프트웨어와 데이터에는 각각의 라이선스가 적용됩니다.
