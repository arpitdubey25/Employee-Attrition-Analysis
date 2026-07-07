"""
train.py - Model training & evaluation for Employee Attrition
Generates figures 07-09 and outputs/metrics.json
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json, os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, roc_curve, confusion_matrix)

sns.set_style("whitegrid")
os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("models", exist_ok=True)

df = pd.read_csv("data/employee_attrition.csv", encoding="utf-8-sig")
df = df.drop(columns=["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"], errors="ignore")

y = (df["Attrition"] == "Yes").astype(int)
X = df.drop(columns=["Attrition"])

cat_cols = X.select_dtypes(include="object").columns
for c in cat_cols:
    X[c] = LabelEncoder().fit_transform(X[c])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=42),
}

results = {}
roc_data = {}
best_model_name, best_auc = None, -1
best_model, best_pred = None, None

for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_s, y_train)
        pred = model.predict(X_test_s)
        proba = model.predict_proba(X_test_s)[:, 1]
    else:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred)
    rec = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    auc = roc_auc_score(y_test, proba)

    results[name] = {"accuracy": round(acc, 3), "precision": round(prec, 3),
                      "recall": round(rec, 3), "f1": round(f1, 3), "roc_auc": round(auc, 3)}
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_data[name] = (fpr, tpr, auc)

    if auc > best_auc:
        best_auc = auc
        best_model_name = name
        best_model = model
        best_pred = pred

print(json.dumps(results, indent=2))
with open("outputs/metrics.json", "w") as f:
    json.dump(results, f, indent=2)

# 07 - ROC curves
plt.figure(figsize=(7, 6))
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Attrition Models")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/figures/07_roc_curves.png", dpi=110)
plt.close()

# 08 - Confusion matrix (best model)
cm = confusion_matrix(y_test, best_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
            xticklabels=["Stay", "Leave"], yticklabels=["Stay", "Leave"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix - {best_model_name}")
plt.tight_layout()
plt.savefig("outputs/figures/08_confusion_matrix.png", dpi=110)
plt.close()

# 09 - Feature importance (Random Forest)
rf = models["Random Forest"]
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(15)
plt.figure(figsize=(8, 6))
importances[::-1].plot(kind="barh", color="teal")
plt.title("Top 15 Feature Importances (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("outputs/figures/09_feature_importance.png", dpi=110)
plt.close()

print(f"\nBest model: {best_model_name} (ROC-AUC={best_auc:.3f})")
print("Training complete. Figures & metrics saved to outputs/")
