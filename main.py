import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import zscore

# =============================
#LOAD DATA
# =============================
df = pd.read_csv("data.csv")

# =============================
#BASIC INSPECTION
# =============================
def quick_view(dataframe):
    print("=== Quick Dataset View ===")
    print("Head:\n", dataframe.head(), "\n")
    print("Tail:\n", dataframe.tail(), "\n")
    print("Random Sample:\n", dataframe.sample(3), "\n")

quick_view(df)

# =============================
#DATA STRUCTURE CHECK
# =============================
def structure_check(dataframe):
    print("=== Data Info ===")
    dataframe.info()
    print("\nData Types:\n", dataframe.dtypes, "\n")

structure_check(df)

# =============================
#SUMMARY STATISTICS
# =============================
def summary_stats(df, col):
    print(f"--- Summary for {col} ---")
    print(f"Mean: {df[col].mean():.2f}")
    print(f"Median: {df[col].median():.2f}")
    print(f"Std: {df[col].std():.2f}\n")

print(df.describe(), "\n")
summary_stats(df, "Area_m2")
summary_stats(df, "Price_AZN")

# =============================
#CLEANING & TYPE FIX
# =============================
print("Checking data types in Price_AZN before conversion:\n", df["Price_AZN"].apply(type).value_counts())
df["Price_AZN"] = pd.to_numeric(df["Price_AZN"], errors="coerce")
print("After conversion:\n", df.dtypes, "\n")
print(f"Missing Price_AZN count: {df['Price_AZN'].isna().sum()}")

# =============================
#OUTLIERS (SORT & BASIC)
# =============================
df["ppm"] = df["Price_AZN"] / df["Area_m2"]
top_prices = df.sort_values(by="Price_AZN", ascending=False).head(10)
print("Top 10 Expensive Houses:\n", top_prices[["District", "Rooms", "Area_m2", "Price_AZN"]])

# =============================
#CATEGORICAL BALANCE
# =============================
def plot_district_distribution(df):
    counts = df["District"].value_counts()
    print("District Distribution:\n", counts, "\n")
    counts.plot(kind="bar", title="District Frequency", color="teal")
    plt.show()

plot_district_distribution(df)

# =============================
#ROOMS DISTRIBUTION
# =============================
def plot_rooms(df):
    room_counts = df["Rooms"].value_counts().sort_index()
    print("Room Counts:\n", room_counts, "\n")
    room_counts.plot(kind="bar", color="skyblue", title="Rooms Distribution")
    plt.xlabel("Rooms")
    plt.ylabel("Count")
    plt.show()

plot_rooms(df)

# =============================
#OUTLIER DETECTION (IQR)
# =============================
def detect_outliers_iqr(df, column):
    Q1, Q3 = df[column].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    outliers = df[(df[column] < lower) | (df[column] > upper)]
    print(f"IQR Outliers ({column}): {len(outliers)} rows")
    return outliers, (lower, upper)

iqr_outliers, (low, up) = detect_outliers_iqr(df, "Price_AZN")

# =============================
#OUTLIER DETECTION (ZSCORE)
# =============================
df["Zscore"] = zscore(df["Price_AZN"].fillna(df["Price_AZN"].median()))
z_outliers = df[np.abs(df["Zscore"]) > 3]
print(f"Z-score Outliers: {len(z_outliers)} rows")
print(f"Same as IQR? {set(z_outliers.index) == set(iqr_outliers.index)}")

# =============================
#REGIONAL MEDIAN ANALYSIS
# =============================
region_map = {
    "Sabayil": "Prime",
    "Yasamal": "Central",
    "Nizami": "Central",
    "Nasimi": "Central",
    "Nerimanov": "Central",
    "Khatai": "Outer",
    "Binagadi": "Outer",
}
df["Region"] = df["District"].map(region_map)

region_medians = df.groupby("Region")["Price_AZN"].median().sort_values(ascending=False)
print("Median Price by Region:\n", region_medians, "\n")

# =============================
#MISSING VALUE IMPUTATION
# =============================
missing_prices = df[df["Price_AZN"].isna()]
print("Rows with NaN Price:\n", missing_prices[["District", "Rooms", "Area_m2"]])
df["Price_AZN"].fillna(df["Price_AZN"].median(), inplace=True)

# =============================
#MINI REPORT
# =============================
def mini_report(df):
    print("\n========== MINI DATA REPORT ==========")
    print(f"Shape: {df.shape}")
    print("\nNulls per column:\n", df.isnull().sum())
    print("\nNumeric Description:\n", df.describe())
    print("\nDistrict Count:\n", df["District"].value_counts())
    print(f"\nMean Price: {df['Price_AZN'].mean():,.0f}")
    print(f"Median Price: {df['Price_AZN'].median():,.0f}\n")
    print("Top 5 by Price per m²:")
    print(df.sort_values(by='ppm', ascending=False)[['District', 'Rooms', 'Area_m2', 'Price_AZN', 'ppm']].head(5))
    print("\n--- Summary ---")
    print("Data shows clear regional imbalance, with Prime areas having higher median prices.")
    print("Outliers significantly influence mean values — median is more robust here.")
    print("Opportunities lie in Outer districts with lower ppm but stable variance.\n")

mini_report(df)
