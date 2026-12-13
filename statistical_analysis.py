import os
import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# STEP 1: PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATABASE_PATH = os.path.join(
    BASE_DIR, "database", "telecom_churn.db"
)

CHART_DIR = os.path.join(BASE_DIR, "charts")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

os.makedirs(CHART_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 65)
print("TELECOM CUSTOMER CHURN - STATISTICAL ANALYSIS")
print("=" * 65)

# ==========================================
# STEP 2: DATABASE CONNECTION
# ==========================================

if not os.path.exists(DATABASE_PATH):
    raise FileNotFoundError(
        f"Database not found: {DATABASE_PATH}"
    )

conn = sqlite3.connect(DATABASE_PATH)

# Automatically identify the database table
tables = pd.read_sql_query(
    "SELECT name FROM sqlite_master WHERE type='table'",
    conn
)

if tables.empty:
    raise ValueError("No tables found in database!")

TABLE_NAME = tables.iloc[0]["name"]

df = pd.read_sql_query(
    f'SELECT * FROM "{TABLE_NAME}"',
    conn
)

conn.close()

# ==========================================
# STEP 3: CLEAN COLUMN NAMES
# ==========================================

df.columns = [
    str(col).strip().replace(" ", "_")
    for col in df.columns
]

print("\nDATABASE LOADED SUCCESSFULLY")
print("Table:", TABLE_NAME)
print("Total records:", len(df))
print("Total columns:", len(df.columns))

# Convert numeric-looking columns
for col in df.columns:
    if df[col].dtype == "object":
        converted = pd.to_numeric(df[col], errors="coerce")

        if converted.notna().sum() > 0:
            if converted.notna().sum() >= df[col].notna().sum() * 0.8:
                df[col] = converted

# ==========================================
# STEP 4: NUMERIC DATA SELECTION
# ==========================================

numeric_df = df.select_dtypes(include=np.number)

if numeric_df.empty:
    raise ValueError("No numeric columns found!")

print("\nNUMERIC COLUMNS:")
print(list(numeric_df.columns))

# ==========================================
# STEP 5: DESCRIPTIVE STATISTICS
# ==========================================

print("\n" + "=" * 65)
print("1. DESCRIPTIVE STATISTICS")
print("=" * 65)

statistics = numeric_df.describe().T

statistics["mode"] = numeric_df.mode().iloc[0]
statistics["variance"] = numeric_df.var()
statistics["standard_deviation"] = numeric_df.std()
statistics["median"] = numeric_df.median()
statistics["25th_percentile"] = numeric_df.quantile(0.25)
statistics["75th_percentile"] = numeric_df.quantile(0.75)
statistics["90th_percentile"] = numeric_df.quantile(0.90)

print(statistics.to_string())

statistics.to_csv(
    os.path.join(OUTPUT_DIR, "descriptive_statistics.csv")
)

# ==========================================
# STEP 6: CHURN PROBABILITY
# ==========================================

print("\n" + "=" * 65)
print("2. CHURN STATISTICAL ANALYSIS")
print("=" * 65)

churn_col = next(
    (col for col in df.columns
     if col.lower().replace("_", "") == "churnvalue"),
    None
)

if churn_col is None:
    churn_col = next(
        (col for col in df.columns
         if col.lower().replace("_", "") == "churn"),
        None
    )

if churn_col is not None:

    churn_data = pd.to_numeric(
        df[churn_col], errors="coerce"
    ).dropna()

    churn_probability = (churn_data == 1).mean()

    print("Total customers:", len(churn_data))
    print("Churned customers:", (churn_data == 1).sum())
    print("Churn probability:", round(churn_probability, 4))
    print("Churn percentage:",
          round(churn_probability * 100, 2), "%")

else:
    print("Churn column not identified.")

# ==========================================
# STEP 7: CORRELATION ANALYSIS
# ==========================================

print("\n" + "=" * 65)
print("3. CORRELATION ANALYSIS")
print("=" * 65)

correlation = numeric_df.corr()

print(correlation.to_string())

correlation.to_csv(
    os.path.join(OUTPUT_DIR, "correlation_matrix.csv")
)

# ==========================================
# STEP 8: CORRELATION WITH CHURN
# ==========================================

if churn_col in numeric_df.columns:

    churn_correlation = correlation[churn_col].sort_values(
        ascending=False
    )

    print("\nCORRELATION WITH CHURN:")
    print(churn_correlation.to_string())

    churn_correlation.to_csv(
        os.path.join(OUTPUT_DIR, "churn_correlation.csv")
    )

# ==========================================
# STEP 9: HISTOGRAM
# ==========================================

print("\nGenerating histogram...")

for col in numeric_df.columns[:6]:

    plt.figure(figsize=(8, 5))

    sns.histplot(
        numeric_df[col].dropna(),
        kde=True
    )

    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.tight_layout()

    filename = f"histogram_{col}.png"

    plt.savefig(
        os.path.join(CHART_DIR, filename)
    )

    plt.close()

# ==========================================
# STEP 10: BOXPLOT
# ==========================================

print("Generating boxplots...")

for col in numeric_df.columns[:6]:

    plt.figure(figsize=(8, 5))

    sns.boxplot(x=numeric_df[col].dropna())

    plt.title(f"Boxplot of {col}")
    plt.xlabel(col)
    plt.tight_layout()

    filename = f"boxplot_{col}.png"

    plt.savefig(
        os.path.join(CHART_DIR, filename)
    )

    plt.close()

# ==========================================
# STEP 11: CORRELATION HEATMAP
# ==========================================

print("Generating correlation heatmap...")

plt.figure(figsize=(14, 10))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Telecom Customer Churn Correlation Heatmap")
plt.tight_layout()

plt.savefig(
    os.path.join(CHART_DIR, "correlation_heatmap.png")
)

plt.close()

# ==========================================
# STEP 12: FINAL REPORT
# ==========================================

print("\n" + "=" * 65)
print("STATISTICAL ANALYSIS COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nGenerated files:")
print("1. descriptive_statistics.csv")
print("2. correlation_matrix.csv")
print("3. churn_correlation.csv (if churn column found)")
print("4. Histogram charts")
print("5. Boxplot charts")
print("6. Correlation heatmap")

print("\nCharts folder:", CHART_DIR)
print("Output folder:", OUTPUT_DIR)

print("\nSTAGE 3 COMPLETED!")