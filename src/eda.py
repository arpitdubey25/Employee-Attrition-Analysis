"""
eda.py - Exploratory Data Analysis for Employee Attrition
Generates figures 01-06 in outputs/figures/
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_style("whitegrid")
os.makedirs("outputs/figures", exist_ok=True)

df = pd.read_csv("data/employee_attrition.csv", encoding="utf-8-sig")
print("Shape:", df.shape)
print(df["Attrition"].value_counts())

# 01 - Class balance
plt.figure(figsize=(6, 4))
ax = sns.countplot(x="Attrition", data=df, palette="viridis")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
plt.title("Attrition Class Balance")
plt.tight_layout()
plt.savefig("outputs/figures/01_class_balance.png", dpi=110)
plt.close()

# 02 - Attrition by Department
plt.figure(figsize=(7, 5))
sns.countplot(x="Department", hue="Attrition", data=df, palette="Set2")
plt.title("Attrition by Department")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("outputs/figures/02_attrition_by_department.png", dpi=110)
plt.close()

# 03 - Age distribution by attrition
plt.figure(figsize=(7, 5))
sns.kdeplot(data=df, x="Age", hue="Attrition", fill=True, common_norm=False, palette="mako")
plt.title("Age Distribution by Attrition")
plt.tight_layout()
plt.savefig("outputs/figures/03_age_distribution.png", dpi=110)
plt.close()

# 04 - OverTime impact
plt.figure(figsize=(6, 4))
rate = df.groupby("OverTime")["Attrition"].apply(lambda x: (x == "Yes").mean())
ax = rate.plot(kind="bar", color=["#4c72b0", "#dd8452"])
for i, v in enumerate(rate):
    ax.text(i, v + 0.01, f"{v:.0%}", ha="center")
plt.ylabel("Attrition rate")
plt.title("Attrition Rate by OverTime")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("outputs/figures/04_overtime_impact.png", dpi=110)
plt.close()

# 05 - Monthly Income vs Attrition
plt.figure(figsize=(6, 5))
sns.boxplot(x="Attrition", y="MonthlyIncome", data=df, palette="coolwarm")
plt.title("Monthly Income vs Attrition")
plt.tight_layout()
plt.savefig("outputs/figures/05_income_vs_attrition.png", dpi=110)
plt.close()

# 06 - Correlation heatmap (numeric)
plt.figure(figsize=(12, 9))
numeric_df = df.select_dtypes(include=[np.number]).drop(columns=["EmployeeCount", "StandardHours"], errors="ignore")
sns.heatmap(numeric_df.corr(), cmap="coolwarm", center=0, annot=False)
plt.title("Correlation Heatmap (Numeric Features)")
plt.tight_layout()
plt.savefig("outputs/figures/06_correlation_heatmap.png", dpi=110)
plt.close()

# Key insight numbers for README
overall_rate = (df["Attrition"] == "Yes").mean()
top_dept = df.groupby("Department")["Attrition"].apply(lambda x: (x == "Yes").mean()).idxmax()
ot_yes = rate["Yes"]
ot_no = rate["No"]

with open("outputs/eda_summary.txt", "w") as f:
    f.write(f"Overall attrition rate: {overall_rate:.1%}\n")
    f.write(f"Highest attrition department: {top_dept}\n")
    f.write(f"Attrition rate - OverTime Yes: {ot_yes:.1%}, No: {ot_no:.1%}\n")

print("EDA complete. Figures saved to outputs/figures/")
