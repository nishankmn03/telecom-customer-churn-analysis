# ==========================================================
# PROJECT: TELECOM CHURN - PROBABILITY FROM CUSTOMER RECORDS
# STAGE 2: PROBABILITY ANALYSIS
# ==========================================================

import pandas as pd
import numpy as np
import sqlite3
import os
import matplotlib.pyplot as plt
import seaborn as sns

# STEP 1: PROJECT PATHS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATABASE_PATH = os.path.join(
    BASE_DIR, "database", "telecom_churn.db"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
CHART_DIR = os.path.join(BASE_DIR, "charts")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)

print("=" * 60)
print("TELECOM CUSTOMER CHURN PROBABILITY ANALYSIS")
print("=" * 60)

# STEP 2: CONNECT TO SQLITE DATABASE

if not os.path.exists(DATABASE_PATH):
    raise FileNotFoundError("Database not found!")

connection = sqlite3.connect(DATABASE_PATH)

try:
    df = pd.read_sql_query(
        "SELECT * FROM customers", connection
    )
finally:
    connection.close()

print("\nDATABASE LOADED SUCCESSFULLY")
print("Total records:", len(df))

# STEP 3: CHECK REQUIRED COLUMNS

required_columns = [
    "Churn Value",
    "Contract",
    "Internet Service"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# STEP 4: DATA CLEANING

df["Churn Value"] = pd.to_numeric(
    df["Churn Value"], errors="coerce"
)

df = df.dropna(
    subset=["Churn Value", "Contract", "Internet Service"]
).copy()

if not df["Churn Value"].isin([0, 1]).all():
    raise ValueError("Churn Value must contain only 0 and 1.")

df["Churn Value"] = df["Churn Value"].astype(int)

total_customers = len(df)

# STEP 5: OVERALL CHURN PROBABILITY

churned = int(df["Churn Value"].sum())
not_churned = total_customers - churned

p_churn = churned / total_customers
p_no_churn = not_churned / total_customers

print("\n1. OVERALL CHURN PROBABILITY")
print("-" * 40)

print("Total customers:", total_customers)
print("Churned customers:", churned)
print("Non-churned customers:", not_churned)

print(f"Probability of churn: {p_churn:.4f}")
print(f"Churn percentage: {p_churn * 100:.2f}%")
print(f"Probability of no churn: {p_no_churn:.4f}")

# STEP 6: CHURN PROBABILITY BY CONTRACT

contract_result = (
    df.groupby("Contract")["Churn Value"]
    .agg(["count", "sum", "mean"])
    .reset_index()
)

contract_result.columns = [
    "Contract",
    "Total Customers",
    "Churned Customers",
    "Churn Probability"
]

contract_result["Churn Percentage"] = (
    contract_result["Churn Probability"] * 100
)

print("\n2. CHURN PROBABILITY BY CONTRACT")
print("-" * 40)
print(contract_result.to_string(index=False))

# STEP 7: CHURN PROBABILITY BY INTERNET SERVICE

internet_result = (
    df.groupby("Internet Service")["Churn Value"]
    .agg(["count", "sum", "mean"])
    .reset_index()
)

internet_result.columns = [
    "Internet Service",
    "Total Customers",
    "Churned Customers",
    "Churn Probability"
]

internet_result["Churn Percentage"] = (
    internet_result["Churn Probability"] * 100
)

print("\n3. CHURN PROBABILITY BY INTERNET SERVICE")
print("-" * 40)
print(internet_result.to_string(index=False))

# STEP 8: CONDITIONAL PROBABILITY TABLES

contract_table = pd.crosstab(
    df["Contract"],
    df["Churn Value"],
    normalize="index"
)

contract_table = contract_table.rename(columns={
    0: "No Churn",
    1: "Churn"
})

internet_table = pd.crosstab(
    df["Internet Service"],
    df["Churn Value"],
    normalize="index"
)

internet_table = internet_table.rename(columns={
    0: "No Churn",
    1: "Churn"
})

print("\n4. CONDITIONAL PROBABILITY - CONTRACT")
print(contract_table.round(4))

print("\n5. CONDITIONAL PROBABILITY - INTERNET SERVICE")
print(internet_table.round(4))

# STEP 9: SAVE RESULTS

contract_result.to_csv(
    os.path.join(OUTPUT_DIR, "contract_churn_probability.csv"),
    index=False
)

internet_result.to_csv(
    os.path.join(OUTPUT_DIR, "internet_churn_probability.csv"),
    index=False
)

contract_table.to_csv(
    os.path.join(OUTPUT_DIR, "contract_probability_table.csv")
)

internet_table.to_csv(
    os.path.join(OUTPUT_DIR, "internet_probability_table.csv")
)

summary = pd.DataFrame({
    "Metric": [
        "Total Customers",
        "Churned Customers",
        "Non-Churned Customers",
        "Churn Probability",
        "No Churn Probability"
    ],
    "Value": [
        total_customers,
        churned,
        not_churned,
        p_churn,
        p_no_churn
    ]
})

summary.to_csv(
    os.path.join(OUTPUT_DIR, "overall_churn_summary.csv"),
    index=False
)

# STEP 10: OVERALL CHURN CHART

plt.figure(figsize=(7, 5))

plt.bar(
    ["Churned", "Not Churned"],
    [churned, not_churned]
)

plt.title("Overall Customer Churn")
plt.xlabel("Customer Status")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "overall_churn.png")
)

plt.close()

# STEP 11: CONTRACT CHURN CHART

plt.figure(figsize=(9, 5))

sns.barplot(
    data=contract_result,
    x="Contract",
    y="Churn Percentage"
)

plt.title("Churn Probability by Contract")
plt.xlabel("Contract Type")
plt.ylabel("Churn Percentage")

plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "contract_churn.png")
)

plt.close()

# STEP 12: INTERNET SERVICE CHART

plt.figure(figsize=(9, 5))

sns.barplot(
    data=internet_result,
    x="Internet Service",
    y="Churn Percentage"
)

plt.title("Churn Probability by Internet Service")
plt.xlabel("Internet Service")
plt.ylabel("Churn Percentage")

plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "internet_churn.png")
)

plt.close()

# STEP 13: NUMPY VALIDATION

print("\n6. PROBABILITY VALIDATION")
print("-" * 40)

print("Sum of probabilities:", p_churn + p_no_churn)

print(
    "Probability is valid:",
    np.isclose(p_churn + p_no_churn, 1.0)
)

# STEP 14: FINAL STATUS

print("\n" + "=" * 60)
print("STAGE 2 COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\nCSV results saved in:", OUTPUT_DIR)
print("Charts saved in:", CHART_DIR)

print("\nCheck your output and charts folders.")