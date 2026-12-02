# 특성 공학 파이프라인 구현 및 성능 비교

**과제 3 · Telco Customer Churn · Google Colab**

통신사 고객 이탈 여부를 예측하기 위해 결측치 처리, 범주형 인코딩, 스케일링, 파생 변수 생성 및 변수 선택 전략을 비교한 머신러닝 프로젝트입니다.

## 데이터셋

| 항목 | 내용 |
|---|---|
| 데이터 | [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| 크기 | 7,043행 × 21열 |
| 타겟 | `Churn` (No: 유지, Yes: 이탈) |
| 문제 유형 | 지도학습 이진 분류 |
| 비교 모델 | Logistic Regression, Random Forest |

## 실험 내용

1. **EDA** — 결측치 비율, 이상치(IQR), Histogram, Boxplot, Heatmap, Countplot
2. **특성 공학** — Mean / Median / Most Frequent, One-Hot / Ordinal, Standard / MinMax / Robust
3. **파생 변수 3종** — `TenureGroup`, `ServiceCount`, `AvgChargeRatio`
4. **변수 선택** — `SelectKBest`(인코딩 후 Top-12), 선택 전후 교차검증 성능 비교
5. **모델 평가** — Base 및 Exp-1~3, 모델 2종의 5-fold 교차검증 비교
6. **추가 분석** — `Pipeline`, `GridSearchCV`, Random Forest Feature Importance, SHAP

## 주요 결과

| 지표 | 값 |
|---|---:|
| 교차검증 최고 조합 | Exp-3 / Random Forest |
| 최고 CV F1 | 0.6305 |
| GridSearchCV 최고 CV F1 | 0.6377 |
| 최종 테스트 F1 | 0.6105 |
| 최종 테스트 ROC-AUC | 0.8305 |

위 결과는 과제 노트북에 저장된 실행 결과이며, 환경이나 데이터 버전에 따라 재실행 시 차이가 발생할 수 있습니다.

## 실행 방법

1. 저장소의 **`.ipynb` 파일**을 열고 **Open in Colab** 링크를 선택합니다.
2. Colab에서 **런타임 → 모두 실행**을 선택합니다.
3. 공개 데이터 다운로드부터 EDA, 특성 공학, 교차검증 및 최종 모델 평가까지 순서대로 실행됩니다.

실험의 재현성을 위해 `random_state=42`, 층화 80:20 학습/테스트 분할, 학습 데이터 내부 5-fold 교차검증을 사용했습니다. 모델 선택과 튜닝 이후 홀드아웃 테스트 세트를 평가합니다.

## 참고

- [Kaggle: Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- [IBM 공개 데이터](https://github.com/IBM/telco-customer-churn-on-icp4d)
