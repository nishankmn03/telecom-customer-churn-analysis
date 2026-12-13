import os
import re
import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# STEP 1: PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATABASE_PATH = os.path.join(
    BASE_DIR, "database", "telecom_churn.db"
)

CHARTS_DIR = os.path.join(BASE_DIR, "charts")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

os.makedirs(CHARTS_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 65)
print("TELECOM CUSTOMER CHURN - DATA VISUALIZATION")
print("=" * 65)

# ==========================================
# STEP 2: LOAD DATABASE
# ==========================================

if not os.path.exists(DATABASE_PATH):
    raise FileNotFoundError("Database not found!")

connection = sqlite3.connect(DATABASE_PATH)

df = pd.read_sql_query(
    "SELECT * FROM customers", connection
)

connection.close()

print("\nDATABASE LOADED SUCCESSFULLY")
print("Total customers:", len(df))

# ==========================================
# STEP 3: NORMALIZE COLUMN NAMES
# ==========================================

def normalize_column(name):
    return re.sub(
        r"[^a-z0-9]",
        "",
        str(name).strip().lower()
    )

column_lookup = {
    normalize_column(col): col
    for col in df.columns
}

def find_column(possible_names):
    for name in possible_names:
        key = normalize_column(name)

        if key in column_lookup:
            return column_lookup[key]

    raise ValueError(
        f"Required column not found: {possible_names}\n"
        f"Available columns: {df.columns.tolist()}"
    )

# Automatically identify actual database columns

CHURN_COL = find_column([
    "Churn_Value",
    "Churn Value",
    "Churn"
])

CONTRACT_COL = find_column([
    "Contract",
    "Contract Type"
])

INTERNET_COL = find_column([
    "Internet_Service",
    "Internet Service",
    "InternetService"
])

TENURE_COL = find_column([
    "Tenure_Months",
    "Tenure Months"
])

CHARGES_COL = find_column([
    "Monthly_Charges",
    "Monthly Charges"
])

print("\nREQUIRED COLUMNS IDENTIFIED:")
print("Churn:", CHURN_COL)
print("Contract:", CONTRACT_COL)
print("Internet:", INTERNET_COL)
print("Tenure:", TENURE_COL)
print("Monthly Charges:", CHARGES_COL)

# ==========================================
# STEP 4: DATA CLEANING
# ==========================================

df[CHURN_COL] = pd.to_numeric(
    df[CHURN_COL], errors="coerce"
)

df[TENURE_COL] = pd.to_numeric(
    df[TENURE_COL], errors="coerce"
)

df[CHARGES_COL] = pd.to_numeric(
    df[CHARGES_COL], errors="coerce"
)

df = df.dropna(
    subset=[
        CHURN_COL,
        CONTRACT_COL,
        INTERNET_COL,
        TENURE_COL,
        CHARGES_COL
    ]
).copy()

df = df[df[CHURN_COL].isin([0, 1])]

df["Churn_Status"] = df[CHURN_COL].map({
    0: "Not Churned",
    1: "Churned"
})

print("\nDATA CLEANING COMPLETED")
print("Valid records:", len(df))

# ==========================================
# STEP 5: CHURN DISTRIBUTION
# ==========================================

print("\n1. GENERATING CHURN DISTRIBUTION")

churn_counts = df["Churn_Status"].value_counts()

plt.figure(figsize=(8, 6))

sns.barplot(
    x=churn_counts.index,
    y=churn_counts.values
)

plt.title("Customer Churn Distribution")
plt.xlabel("Customer Status")
plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    os.path.join(CHARTS_DIR, "churn_distribution.png")
)

plt.close()

# ==========================================
# STEP 6: CHURN BY CONTRACT
# ==========================================

print("2. GENERATING CONTRACT CHURN CHART")

contract_churn = (
    df.groupby(CONTRACT_COL)[CHURN_COL]
    .mean() * 100
).sort_values(ascending=False)

plt.figure(figsize=(9, 6))

sns.barplot(
    x=contract_churn.index,
    y=contract_churn.values
)

plt.title("Churn Percentage by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Percentage (%)")

plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    os.path.join(CHARTS_DIR, "contract_churn.png")
)

plt.close()

# ==========================================
# STEP 7: CHURN BY INTERNET SERVICE
# ==========================================

print("3. GENERATING INTERNET SERVICE CHART")

internet_churn = (
    df.groupby(INTERNET_COL)[CHURN_COL]
    .mean() * 100
).sort_values(ascending=False)

plt.figure(figsize=(9, 6))

sns.barplot(
    x=internet_churn.index,
    y=internet_churn.values
)

plt.title("Churn Percentage by Internet Service")
plt.xlabel("Internet Service")
plt.ylabel("Churn Percentage (%)")

plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    os.path.join(CHARTS_DIR, "internet_churn.png")
)

plt.close()

# ==========================================
# STEP 8: CUSTOMER TENURE ANALYSIS
# ==========================================

print("4. GENERATING TENURE ANALYSIS")

plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x=TENURE_COL,
    hue="Churn_Status",
    bins=30,
    kde=True
)

plt.title("Customer Tenure Distribution by Churn")
plt.xlabel("Tenure (Months)")
plt.ylabel("Customer Count")

plt.tight_layout()

plt.savefig(
    os.path.join(CHARTS_DIR, "tenure_analysis.png")
)

plt.close()

# ==========================================
# STEP 9: MONTHLY CHARGES ANALYSIS
# ==========================================

print("5. GENERATING MONTHLY CHARGES CHART")

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="Churn_Status",
    y=CHARGES_COL
)

plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Customer Status")
plt.ylabel("Monthly Charges")

plt.tight_layout()

plt.savefig(
    os.path.join(CHARTS_DIR, "monthly_charges_churn.png")
)

plt.close()

# ==========================================
# STEP 10: CORRELATION HEATMAP
# ==========================================

print("6. GENERATING CORRELATION HEATMAP")

numeric_df = df.select_dtypes(include="number")

correlation = numeric_df.corr()

plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Telecom Customer Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    os.path.join(CHARTS_DIR, "correlation_heatmap.png")
)

plt.close()

# ==========================================
# STEP 11: BUSINESS INSIGHTS
# ==========================================

print("\n" + "=" * 65)
print("BUSINESS INSIGHTS")
print("=" * 65)

total_customers = len(df)

churned_customers = int(
    (df[CHURN_COL] == 1).sum()
)

non_churned_customers = int(
    (df[CHURN_COL] == 0).sum()
)

churn_percentage = (
    churned_customers / total_customers
) * 100

print("\nTOTAL CUSTOMERS:", total_customers)
print("CHURNED CUSTOMERS:", churned_customers)
print("NON-CHURNED CUSTOMERS:", non_churned_customers)

print(
    f"OVERALL CHURN PERCENTAGE: {churn_percentage:.2f}%"
)

highest_contract = contract_churn.idxmax()

print("\nHIGHEST CHURN CONTRACT:", highest_contract)

print(
    f"CONTRACT CHURN RATE: {contract_churn.max():.2f}%"
)

highest_internet = internet_churn.idxmax()

print(
    "\nHIGHEST CHURN INTERNET SERVICE:",
    highest_internet
)

print(
    f"INTERNET CHURN RATE: {internet_churn.max():.2f}%"
)

# ==========================================
# STEP 12: SAVE BUSINESS INSIGHTS
# ==========================================

insights = pd.DataFrame({
    "Metric": [
        "Total Customers",
        "Churned Customers",
        "Non-Churned Customers",
        "Overall Churn Percentage",
        "Highest Churn Contract",
        "Highest Contract Churn Rate",
        "Highest Churn Internet Service",
        "Highest Internet Churn Rate"
    ],

    "Result": [
        total_customers,
        churned_customers,
        non_churned_customers,
        round(churn_percentage, 2),
        highest_contract,
        round(contract_churn.max(), 2),
        highest_internet,
        round(internet_churn.max(), 2)
    ]
})

insights.to_csv(
    os.path.join(OUTPUT_DIR, "business_insights.csv"),
    index=False
)

# ==========================================
# STEP 13: SAVE GROUP ANALYSIS
# ==========================================

contract_churn.to_csv(
    os.path.join(OUTPUT_DIR, "contract_churn_analysis.csv")
)

internet_churn.to_csv(
    os.path.join(OUTPUT_DIR, "internet_churn_analysis.csv")
)

# ==========================================
# FINAL RESULT
# ==========================================

print("\n" + "=" * 65)
print("STAGE 3 COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nGENERATED CHARTS:")

for file in sorted(os.listdir(CHARTS_DIR)):
    if file.endswith(".png"):
        print("-", file)

print("\nGENERATED REPORTS:")

for file in sorted(os.listdir(OUTPUT_DIR)):
    if file.endswith(".csv"):
        print("-", file)

print("\nAll visualizations saved successfully!")