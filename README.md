# ICU Mortality Prediction

A machine learning project predicting in-hospital mortality for ICU patients from the MIMIC-III critical care database, built in R with tidymodels. The final weighted ensemble achieved a **Kaggle AUC of 0.917**.

---

## Problem

Given clinical data for ICU patients — vitals, demographics, and secondary diagnoses — predict which patients will die in hospital. The dataset is **heavily imbalanced** (roughly 1 in 10 patients die), so the task is as much about careful feature engineering and honest validation as it is about model choice.

---

## Key Findings from the Data

- Mortality risk concentrated around **age, comorbidity burden, and vital-sign instability** — patients with sepsis or multi-organ failure died at dramatically higher rates.
- **Minimum blood pressure and oxygen saturation were stronger predictors than their means**, suggesting a single deterioration episode matters more than average condition.
- Gender showed minimal difference in mortality.

---

## Approach

### Preprocessing & feature engineering
- Removed physiologically impossible vitals (e.g. HeartRate < 10, SysBP < 20, SpO2 < 40).
- Extracted **comorbidity flags** from secondary diagnoses: sepsis, respiratory/heart/renal/liver failure, shock, coagulopathy, cancer, and a total organ-failure count.
- Winsorised vitals to clinically plausible bounds; engineered **shock index, pulse pressure, MAP ratio, and vital ranges**.
- Added **interaction terms** combining sepsis, organ-failure count, and age.
- **Prevented data leakage** by target-encoding ICD9 codes *inside* each cross-validation fold (`step_lencode_mixed`) rather than on the full data.
- One-hot encoded remaining categoricals.

### Models (out-of-sample AUC)
| Model | Out-of-sample AUC |
|-------|-------------------|
| Logistic Regression (LASSO) | 0.861 |
| kNN (k=50, inverse-distance) | 0.848 |
| Random Forest (mtry=5, 1000 trees) | 0.897 |
| XGBoost (depth=8, lr=0.01) | 0.890 |
| Neural Network (MLP, brulee) | 0.879 |

Random Forest outperformed XGBoost — the comorbidity and vital-sign features responded better to bagging than boosting.

### Final ensemble
All models were blended with weights chosen by exhaustive search over 1,766 combinations on the holdout set. Logistic regression was excluded (it consistently reduced ensemble performance). Final weights: **XGB 0.40 · RF 0.45 · kNN 0.05 · NN 0.10**, achieving a **Kaggle AUC of 0.917**.

---

## Tools

R · tidymodels · brulee (neural network) · xgboost · ranger (random forest)

---

## Files

- `icu_mortality_modeling.qmd` — modeling notebook (source)
- `icu_mortality_modeling.html` — rendered notebook with code and results
- `icu_mortality_report.pdf` — summary report

---

## Data

This project uses the **MIMIC-III** critical care database, which is **credentialed, restricted-access data** governed by a data-use agreement. The raw patient data is **not included in this repository** and cannot be redistributed. Access requires completing the required training and credentialing via [PhysioNet](https://physionet.org/content/mimiciii/).

---

*Portfolio project demonstrating end-to-end applied machine learning — clinical feature engineering, leakage-safe cross-validation, model comparison, and ensembling.*
