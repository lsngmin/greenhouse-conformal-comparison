# 실험 실행 안내

[English](README.md) | **한국어** · [저장소 소개](../README.ko.md)

`RESCP_DATA_ROOT`를 압축 해제한 `data_archive` 폴더로 지정합니다. 아래 명령은 예측 및 보정 환경에서 실행하며, 시뮬레이션 생성에는 GreenLight-Gym 환경을 사용합니다.

## 결과 및 동작 검증

```bash
python experiments/verify_scope.py
python experiments/verify_release.py
python experiments/base/test_engine.py
python experiments/base/test_production.py
```

보정 엔진 검증에서는 오차 확인 시점, 아직 확인되지 않은 실제값이 예측 구간에 영향을 주지 않는지, 오래된 잔차의 제거, 중단 후 재개 시 결과의 일치 여부를 확인합니다. 검증 기록은 지정한 데이터 폴더에 저장됩니다.

## 실험별 실행

```bash
python experiments/phase2_mod3/mod3_spci_experiment.py
python experiments/phase2_mod6/mod6_sym_asym_experiment.py
python experiments/phase3_mod12/mod12_opposite_eval.py
python experiments/extra/run_spci_complete.py
python experiments/phase2_mod11/mod11_sensitivity_experiment.py
python experiments/extra/check_aci_asym_sensitivity.py
```

각 실험은 계산 시간이 오래 걸릴 수 있으며, 결과를 지정한 데이터 폴더에 씁니다. 내려받은 결과를 보존하려면 데이터 사본을 사용하세요. 실측 자료의 실행 대상 예측기는 최종 연구에서 사용한 `lgbm`과 `gru`입니다.

SPCI를 제외한 기본 다섯 방법은 `base/worker.py`에서 `tune`, `forecast`, `evaluate` 작업과 JSON 인자를 받아 실행합니다. SPCI는 별도 스크립트로 평가합니다. 기본 방향 변경 조건은 `base/conditions.json`, 반대 방향 조건은 `additional/phase3_mod12/conditions_opp.json`에 기록되어 있습니다. `base/simulate.py`는 설정 유지 궤적을 생성한 뒤 변경 조건을 분기합니다. 데이터 패키지에는 연구에 사용한 궤적과 점 예측값이 저장되어 있습니다.

## 그림 파일과 작성 코드

데이터 패키지의 PDF 6개는 최종 논문 소스에 포함된 그림과 동일합니다. 그래프 작성 코드에는 ACI-asym을 포함한 그림 5의 네 방법이 들어 있습니다. 같은 결과로 그래프를 생성하지만 PDF 배치와 글꼴은 제출본과 다를 수 있습니다. 그림 1–3은 연구 과정과 절차를 설명하는 개념도입니다.

## 결과 파일의 범위

`reported_tables/index.json`에는 최종 표 18개의 LaTeX 라벨이 기록되어 있습니다. 표 파일은 원고에서 추출한 내용입니다. `tables_data/`에는 대조에 사용한 요약 결과와 SPCI 추가 결과가 있으며, 세부 결과는 `base/analysis/`, `additional/`, `extra/`, `spci_complete/`에 있습니다. 데이터 패키지에는 파일 목록과 해시도 포함됩니다. 일부 ACI-asym 민감도 결과는 실행별 기록 대신 요약 CSV로 보관되어 있으며 생성 코드도 포함되어 있습니다.

`paper_scope.json`에 실험과 논문 표의 대응 관계를 정리했습니다. 가중 요소 제거, 회복 시간, 목표 포함률 변경, 리저버 난수 시드 반복과 LightGBM 및 GRU 이외의 예측기는 배포본에서 제외했습니다. 부록의 버퍼 비교는 SWCP, ACI-asym, ResCP를, 초기 시간대 비교는 SWCP, ACI, ACI-asym, ResCP를 포함합니다. 전체 모델 재학습과 전체 시뮬레이션 재실행은 이번 배포 파일 점검에 포함되지 않았습니다.
