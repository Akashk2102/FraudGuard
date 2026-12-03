# FraudGuard – Model Comparison & Evaluation Report

## 1. Dataset & Leakage-Free Experimental Setup

- **Dataset**: OpenML `creditcard` (ID `1597`, Version `1` / `V1_250615`, ULB European Cardholder Transactions, `Public` / `DbCL v1.0`).
- **Raw Size**: `284,807` transactions × `31` columns (`Time`, `V1`–`V28`, `Amount`, `Class`), `0` missing values, `1,081` exact duplicates (`1,062` legitimate, `19` fraudulent, `0` conflicting labels).
- **Cleaned Size**: `283,726` unique transactions (`283,253` legitimate, `473` fraudulent = `0.1667%`).
- **Chronological Split (No Timestamp Overlap)**:
  - **Train (`60%`)**: `170,235` rows (`342` frauds, `0.2009%`, `Time = [0, 120392]s`)
  - **Validation (`20%`)**: `56,745` rows (`57` frauds, `0.1004%`, `Time = [120393, 145233]s`)
  - **Test (`20%`)**: `56,746` rows (`74` frauds, `0.1304%`, `Time = [145234, 172792]s`, locked until Stage 12)
- **Leakage Controls**:
  - `TransactionFeatureEngineer` is strictly row-wise and drops raw monotonic `Time`.
  - `SimpleImputer(strategy="median")` and `RobustScaler()` are fit **only** on training data inside the Scikit-learn `Pipeline`.
  - `SMOTE` and `RandomUnderSampler` are applied **only inside training CV folds** via `imblearn.pipeline.Pipeline`.

---

## 2. Model Family Comparison (Stage 8 – Validation Set, Threshold `0.50`)

| Model | Train PR-AUC | Val PR-AUC | Gen Gap | Val ROC-AUC | Recall @ 0.1% FPR | Val Precision | Val Recall | Train Time | Predict Speed | Interpretability |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `logistic_regression` | 0.7305 | **0.7846** | -0.0541 | **0.9765** | **0.7895** | 0.0230 | 0.8947 | 3.54s | 1.99 ms/1k | High (linear log-odds weights) |
| `xgboost` | 0.9971 | 0.7789 | +0.2182 | 0.9764 | **0.7895** | 0.6567 | 0.7719 | **3.28s** | 1.96 ms/1k | Medium (TreeSHAP) |
| `random_forest` | 0.9768 | 0.7683 | +0.2085 | 0.9615 | **0.7895** | **0.9130** | 0.7368 | 14.18s | 2.80 ms/1k | Medium (TreeSHAP) |
| `decision_tree` | 0.7736 | 0.6263 | +0.1473 | 0.8921 | 0.7544 | 0.0344 | 0.7895 | 5.45s | **1.29 ms/1k** | High (if/else rules) |
| `isolation_forest` | 0.3229 | 0.0283 | +0.2946 | 0.9462 | 0.0000 | 0.0099 | 0.0175 | 3.53s | 8.88 ms/1k | Low–Medium (unsupervised path score) |

**Key Insight**: `isolation_forest` scored `0.9462` ROC-AUC yet only `0.0283` PR-AUC, proving why ROC-AUC alone can look deceptively high on severely imbalanced datasets when unsupervised anomalies include legitimate large transactions.

---

## 3. Imbalance Handling Comparison (Stage 9 – 3-Fold Train CV & Validation)

| Experiment | CV PR-AUC (Mean ± Std) | Val PR-AUC | Val ROC-AUC | Recall @ 0.1% FPR | Val Precision | Val Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `logreg__class_weighted` | 0.7539 ± 0.0096 | **0.7846** | 0.9765 | **0.7895** | 0.0230 | 0.8947 |
| `xgboost__unweighted` | **0.8657 ± 0.0190** | 0.7839 | **0.9823** | **0.7895** | **0.8367** | 0.7193 |
| `logreg__smote_0.1` | 0.7669 ± 0.0083 | 0.7744 | 0.9695 | **0.7895** | 0.2527 | 0.8246 |
| `xgboost__class_weighted` | 0.8520 ± 0.0128 | 0.7703 | 0.9781 | **0.7895** | 0.3802 | 0.8070 |
| `xgboost__smote_0.1` | 0.8620 ± 0.0113 | 0.7645 | 0.9683 | 0.7719 | 0.5057 | 0.7719 |
| `xgboost__rus_0.1` | 0.7967 ± 0.0310 | 0.7583 | 0.9802 | **0.7895** | 0.1655 | 0.8246 |
| `logreg__unweighted` | 0.7612 ± 0.0156 | 0.7009 | 0.9720 | 0.7719 | 0.8108 | 0.5263 |
| `logreg__rus_0.1` | 0.7538 ± 0.0131 | 0.6321 | 0.9736 | 0.7544 | 0.1230 | 0.8246 |

---

## 4. Hyperparameter Tuning (Stage 10 – Validation Selection)

| Tuned Model | 3-Fold CV PR-AUC | Val PR-AUC | Val ROC-AUC | Recall @ 0.1% FPR |
| :--- | :---: | :---: | :---: | :---: |
| **`xgboost_tuned`** *(Selected)* | **0.8680** | **0.7922** | **0.9834** | **0.7895** |
| `random_forest_tuned` | 0.8513 | 0.7495 | 0.9683 | 0.7895 |
| `logistic_regression_tuned` | 0.7636 | 0.7003 | 0.9718 | 0.7895 |

Winning hyperparameters (`xgboost_tuned`): `n_estimators=500`, `max_depth=6`, `learning_rate=0.05`, `min_child_weight=5`, `subsample=0.85`, `colsample_bytree=0.75`, `reg_lambda=1.0`, `scale_pos_weight=496.76`.

---

## 5. Threshold Optimization (Stage 11 – Validation Set Only)

| Strategy | Threshold | Precision | Recall | F1 | FPR | Confusion Matrix (Val) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Default `0.50` | `0.5000` | 0.7049 | 0.7544 | 0.7288 | 0.000318 | TN=56,670, FP=18, FN=14, TP=43 |
| **Best F1 (Selected)** | **`0.9800`** | **0.9556** | **0.7544** | **0.8431** | **0.000035** | **TN=56,686, FP=2, FN=14, TP=43** |
| `FPR <= 0.1%` | `0.2547` | 0.6250 | 0.7895 | 0.6977 | 0.000476 | TN=56,661, FP=27, FN=12, TP=45 |
| Cost-Optimal (`FN=100, FP=5`) | `0.2500` | 0.6250 | 0.7895 | 0.6977 | 0.000476 | TN=56,661, FP=27, FN=12, TP=45 |

---

## 6. Final Unbiased Test Evaluation (Stage 12 – `56,746` Rows, `74` Frauds)

| Metric | Default Threshold (`0.50`) | Selected Threshold (`0.9800`) |
| :--- | :---: | :---: |
| **Precision** | 0.8000 | **0.9138** |
| **Recall** | 0.7568 | **0.7162** |
| **F1-score** | 0.7778 | **0.8030** |
| **PR-AUC** | 0.7869 | **0.7869** |
| **ROC-AUC** | 0.9763 | **0.9763** |
| **FPR** | — | **0.000088** (5 false alarms / 56,672 legitimate) |
| **FNR** | — | **0.2838** (21 missed frauds / 74 fraudulent) |
| **Recall @ 1% FPR** | 0.8514 | **0.8514** |
| **Recall @ 0.1% FPR** | 0.7703 | **0.7703** |
| **Confusion Matrix** | TN=56,658, FP=14, FN=18, TP=56 | **TN=56,667, FP=5, FN=21, TP=53** |

---

## 7. Explainable AI (Stage 13 – SHAP)

Top global features on 2,002 test transactions (by `mean(|SHAP|)`):
`V4 (1.7646)`, `V14 (1.7520)`, `V12 (1.0016)`, `pca_l2_norm (0.7883)`, `V10 (0.7430)`, `pca_max_abs (0.7268)`, `V11 (0.7255)`, `V8 (0.5690)`, `V19 (0.4085)`, `V7 (0.4003)`.

> **Causation Caveat**: High SHAP importance indicates predictive correlation learned by the model—it is **not** proof that a feature causes fraud in the real world.
