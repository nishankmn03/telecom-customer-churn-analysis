import os
import sqlite3
import pandas as pd

# PROJECT DIRECTORY
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# FILE PATHS
EXCEL_PATH = os.path.join(
    BASE_DIR, "dataset", "Telco_customer_churn.xlsx"
)

DATABASE_DIR = os.path.join(BASE_DIR, "database")

DATABASE_PATH = os.path.join(
    DATABASE_DIR, "telecom_churn.db"
)

# CREATE DATABASE FOLDER
os.makedirs(DATABASE_DIR, exist_ok=True)

print("=" * 55)
print("TELECOM CHURN DATABASE CREATION")
print("=" * 55)

# CHECK EXCEL FILE
if not os.path.exists(EXCEL_PATH):
    raise FileNotFoundError(
        f"Excel dataset not found: {EXCEL_PATH}"
    )

# READ EXCEL DATA
print("\nReading Excel dataset...")

df = pd.read_excel(EXCEL_PATH)

print("Excel loaded successfully!")
print("Total records:", len(df))
print("Total columns:", len(df.columns))

# CHECK IMPORTANT COLUMNS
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
    raise ValueError(
        f"Required columns missing: {missing}"
    )

# CREATE SQLITE DATABASE
print("\nCreating SQLite database...")

connection = sqlite3.connect(DATABASE_PATH)

try:
    df.to_sql(
        "customers",
        connection,
        if_exists="replace",
        index=False
    )

    # VERIFY DATABASE
    result = pd.read_sql_query(
        "SELECT COUNT(*) AS total FROM customers",
        connection
    )

    print("\nDATABASE CREATED SUCCESSFULLY!")
    print("Records stored:", result.iloc[0]["total"])

finally:
    connection.close()

print("\nDatabase location:")
print(DATABASE_PATH)

print("\n" + "=" * 55)
print("DATABASE SETUP COMPLETED!")
print("=" * 55)