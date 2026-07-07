# Employee Attrition Analysis

Understand **why employees leave** and predict **who is likely to leave next**, so
HR can act before good people walk out the door. The workflow covers
**data → EDA → classification models → evaluation → feature importance**, using
Logistic Regression, Decision Tree and Random Forest.

> Built as part of the Codec Technologies Data Analytics internship.

---

## Dataset

**IBM HR Analytics Employee Attrition** dataset — 1,470 employees, 35 attributes
(demographics, job role, compensation, satisfaction scores, tenure, etc.).
Target: `Attrition` (Yes/No).

- Overall attrition rate: **16.1%** (237 left out of 1,470) — a moderately
  imbalanced classification problem.

---

## Results at a glance

Evaluated on a stratified 20% hold-out set (`class_weight="balanced"` used to
handle the imbalance instead of oversampling).

| Model               | Accuracy | Precision | Recall | F1    | ROC-AUC |
|---------------------|:--------:|:---------:|:------:|:-----:|:-------:|
| **Logistic Regression** | 0.752 | 0.367     | **0.766** | 0.497 | **0.807** |
| Decision Tree        | 0.759    | 0.342     | 0.553  | 0.423 | 0.638   |
| Random Forest        | 0.820    | 0.350     | 0.149  | 0.209 | 0.778   |

*Trade-off:* Random Forest has the highest **accuracy**, but Logistic
Regression catches far more actual leavers (**recall 0.77**) — for attrition,
missing a flight-risk employee is costlier than a false alarm, so recall and
ROC-AUC matter more than raw accuracy.

**ROC curves | Confusion matrix (best model: Logistic Regression)**

| ![ROC](outputs/figures/07_roc_curves.png) | ![CM](outputs/figures/08_confusion_matrix.png) |
|---|---|

---

## Key EDA insights

* **Overtime is the single biggest red flag** — employees working overtime
  leave at **30.5%**, vs **10.4%** for those who don't (3x difference).
* **Sales** is the department with the highest attrition rate.
* Attrition is concentrated among **younger employees** and those with
  **fewer total working years** — early-tenure flight risk is real.
* Employees who leave tend to have **lower monthly income** than those who stay.

| Attrition by department | OverTime impact |
|---|---|
| ![dept](outputs/figures/02_attrition_by_department.png) | ![ot](outputs/figures/04_overtime_impact.png) |

**Age distribution | Income vs attrition**

| ![age](outputs/figures/03_age_distribution.png) | ![income](outputs/figures/05_income_vs_attrition.png) |
|---|---|

---

## What drives attrition? (Feature Importance)

Random Forest feature importances confirm the EDA:

1. **MonthlyIncome**
2. **OverTime**
3. **Age**
4. **TotalWorkingYears**
5. **DailyRate**
6. **StockOptionLevel**
7. **YearsAtCompany**

![Feature Importance](outputs/figures/09_feature_importance.png)

---

## Project structure

```
Employee-Attrition-Analysis/
├── data/
│   └── employee_attrition.csv   # IBM HR Analytics dataset (1,470 rows)
├── src/
│   ├── eda.py                   # exploratory analysis -> figures 01-06
│   └── train.py                 # model training + evaluation -> figures 07-09, metrics.json
├── outputs/
│   ├── figures/                 # all charts (.png)
│   ├── eda_summary.txt
│   └── metrics.json
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
python src/eda.py       # EDA -> figures 01-06
python src/train.py     # models + evaluation -> figures 07-09, metrics.json
```

## Method

1. **Data** — IBM HR Analytics Employee Attrition dataset; ID/constant columns
   (`EmployeeCount`, `StandardHours`, `Over18`, `EmployeeNumber`) dropped.
2. **Encoding** — categorical columns label-encoded; numeric features
   standardized for the linear model.
3. **Imbalance handling** — `class_weight="balanced"` in all three models so
   the minority (leaver) class isn't ignored.
4. **Models** — Logistic Regression, Decision Tree, Random Forest.
5. **Evaluation** — accuracy, precision, **recall**, F1, **ROC-AUC**, ROC
   curves, confusion matrix, and Random Forest feature importances.

## Business takeaway

Prioritise retention efforts on **overtime-heavy, lower-income, early-career
employees in Sales** — this segment shows the clearest, most actionable
attrition signal. Consider workload audits for chronic overtime and
compensation/benchmarking reviews for at-risk pay bands.

---

*Note: this is a well-known public dataset (IBM HR Analytics) used for
educational purposes; no real employee data is involved.*
