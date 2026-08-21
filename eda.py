import pandas as pd  
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns 
df=pd.read_csv("Bengaluru_House_data.csv")
print("Dataset loaded successfully!")
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

print("\nFirst 5 rows:")
print(df.head())
# Dataset information
print("\nDataset Information:")
print(df.info())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())


df = df.drop_duplicates()

print("\nAfter removing duplicates:")
print("Rows:", df.shape[0])

# Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())
# -----------------------------
# STEP 8: HANDLE MISSING VALUES
# -----------------------------

# Fill missing categorical values
df["society"] = df["society"].fillna("Unknown")
df["location"] = df["location"].fillna("Unknown")
df["size"] = df["size"].fillna("Unknown")

# Fill missing numerical values with median
df["bath"] = df["bath"].fillna(df["bath"].median())
df["balcony"] = df["balcony"].fillna(df["balcony"].median())

# Check missing values after cleaning
print("\nMissing values after cleaning:")
print(df.isnull().sum())
# -----------------------------
# STEP 9: CLEAN SIZE AND SQFT
# -----------------------------

# Extract number of bedrooms from size
df["bhk"] = df["size"].str.extract(r"(\d+)").astype(float)

# Convert total_sqft to numeric
def convert_sqft(value):
    try:
        if "-" in str(value):
            values = str(value).split("-")
            return (float(values[0]) + float(values[1])) / 2
        return float(value)
    except:
        return np.nan

df["total_sqft"] = df["total_sqft"].apply(convert_sqft)

# Remove rows where important numerical values are missing
df = df.dropna(subset=["total_sqft", "bhk", "bath", "price"])

print("\nAfter cleaning size and total_sqft:")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\nNew columns:")
print(df[["size", "bhk", "total_sqft", "bath", "price"]].head())
# -----------------------------
# STEP 10: PRICE PER SQFT
# -----------------------------

# Calculate price per square foot
df["price_per_sqft"] = (df["price"] * 100000) / df["total_sqft"]

print("\nPrice per square foot:")
print(df["price_per_sqft"].describe())

print("\nSample data:")
print(df[["location", "total_sqft", "bhk", "price", "price_per_sqft"]].head())
# -----------------------------
# STEP 11: OUTLIER DETECTION
# -----------------------------

# Check basic statistics
print("\nOutlier Check:")

print("\nTotal Sqft:")
print(df["total_sqft"].describe())

print("\nPrice per Sqft:")
print(df["price_per_sqft"].describe())

print("\nBHK:")
print(df["bhk"].describe())

# Find extreme price-per-sqft values using IQR
Q1 = df["price_per_sqft"].quantile(0.25)
Q3 = df["price_per_sqft"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

print("\nPrice per Sqft limits:")
print("Lower:", lower_limit)
print("Upper:", upper_limit)

print("\nPotential outliers:")
print(
    df[
        (df["price_per_sqft"] < lower_limit) |
        (df["price_per_sqft"] > upper_limit)
    ][["location", "total_sqft", "bhk", "price", "price_per_sqft"]].head(10)
)
# -----------------------------
# STEP 12: VISUALIZATION
# -----------------------------

import matplotlib.pyplot as plt
import seaborn as sns

# 1. Price Distribution
plt.figure(figsize=(8,5))
sns.histplot(df["price"], bins=30, kde=True)
plt.title("House Price Distribution")
plt.xlabel("Price (Lakhs)")
plt.ylabel("Number of Houses")
plt.show()

# 2. Price per Sqft Distribution
plt.figure(figsize=(8,5))
sns.histplot(df["price_per_sqft"], bins=30, kde=True)
plt.title("Price per Sqft Distribution")
plt.xlabel("Price per Sqft")
plt.ylabel("Number of Houses")
plt.show()

# 3. Top 10 Locations by Average Price
top_locations = df.groupby("location")["price"].mean().sort_values(ascending=False).head(10)

plt.figure(figsize=(10,5))
top_locations.plot(kind="bar")
plt.title("Top 10 Locations by Average Price")
plt.xlabel("Location")
plt.ylabel("Average Price (Lakhs)")
plt.xticks(rotation=45)
plt.show()
# -----------------------------
# STEP 13: BHK ANALYSIS
# -----------------------------

# Count houses by BHK
print("\nBHK Distribution:")
print(df["bhk"].value_counts().sort_index())

# Average price for each BHK
print("\nAverage Price by BHK:")
print(df.groupby("bhk")["price"].mean().sort_index())

# Average price per sqft for each BHK
print("\nAverage Price per Sqft by BHK:")
print(df.groupby("bhk")["price_per_sqft"].mean().sort_index())

# Visualization
plt.figure(figsize=(8,5))
df["bhk"].value_counts().sort_index().plot(kind="bar")
plt.title("Number of Houses by BHK")
plt.xlabel("BHK")
plt.ylabel("Number of Houses")
plt.show()
# -----------------------------
# STEP 14: LOCATION ANALYSIS
# -----------------------------

# Number of houses by location
print("\nTop 10 Locations by Number of Houses:")

print(
    df["location"]
    .value_counts()
    .head(10)
)

# Average price by location
print("\nTop 10 Locations by Average Price:")

print(
    df.groupby("location")["price"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

# Average price per sqft by location
print("\nTop 10 Locations by Average Price per Sqft:")

print(
    df.groupby("location")["price_per_sqft"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

# Visualization
top_locations = df["location"].value_counts().head(10)

plt.figure(figsize=(10,5))

top_locations.plot(kind="bar")

plt.title("Top 10 Locations by Number of Houses")
plt.xlabel("Location")
plt.ylabel("Number of Houses")
plt.xticks(rotation=45)

plt.show()
# -----------------------------
# STEP 15: PRICE ANALYSIS
# -----------------------------

# Price statistics
print("\nPrice Statistics:")

print(df["price"].describe())

# Minimum and maximum price
print("\nMinimum Price:")

print(df["price"].min(), "Lakhs")

print("\nMaximum Price:")

print(df["price"].max(), "Lakhs")

# Average price
print("\nAverage House Price:")

print(df["price"].mean(), "Lakhs")

# Median price
print("\nMedian House Price:")

print(df["price"].median(), "Lakhs")

# Price distribution visualization
plt.figure(figsize=(8,5))

plt.hist(df["price"], bins=30)

plt.title("House Price Distribution")

plt.xlabel("Price (Lakhs)")

plt.ylabel("Number of Houses")

plt.show()
# -----------------------------
# STEP 16: AREA vs PRICE
# -----------------------------

# Correlation between area and price
print("\nCorrelation between Total Sqft and Price:")

print(df["total_sqft"].corr(df["price"]))

# Scatter plot
plt.figure(figsize=(8,5))

plt.scatter(df["total_sqft"], df["price"], alpha=0.5)

plt.title("Total Sqft vs House Price")
plt.xlabel("Total Sqft")
plt.ylabel("Price (Lakhs)")

plt.show()
# -----------------------------
# STEP 17: BHK vs PRICE
# -----------------------------

# Average price for each BHK
bhk_price = df.groupby("bhk")["price"].mean().sort_index()

print("\nAverage Price by BHK:")

print(bhk_price)

# Average price per sqft for each BHK
bhk_price_sqft = df.groupby("bhk")["price_per_sqft"].mean().sort_index()

print("\nAverage Price per Sqft by BHK:")

print(bhk_price_sqft)

# Visualization
plt.figure(figsize=(8,5))

bhk_price.plot(kind="bar")

plt.title("Average House Price by BHK")
plt.xlabel("BHK")
plt.ylabel("Average Price (Lakhs)")
plt.xticks(rotation=0)

plt.show()
# -----------------------------
# STEP 18: CORRELATION ANALYSIS
# -----------------------------

# Select numerical columns
numeric_columns = [
    "total_sqft",
    "bath",
    "bhk",
    "price",
    "price_per_sqft"
]

# Calculate correlation
correlation = df[numeric_columns].corr()

print("\nCorrelation Matrix:")
print(correlation)
# -----------------------------
# STEP 19: CORRELATION HEATMAP
# -----------------------------

plt.figure(figsize=(8,6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.show()
# -----------------------------
# STEP 20: FINAL EDA INSIGHTS
# -----------------------------

print("\n" + "=" * 50)
print("FINAL EDA INSIGHTS")
print("=" * 50)

print("\n1. Total number of houses:", len(df))

print("\n2. Average House Price:",
      round(df["price"].mean(), 2), "Lakhs")

print("\n3. Median House Price:",
      round(df["price"].median(), 2), "Lakhs")

print("\n4. Average Price per Sqft:",
      round(df["price_per_sqft"].mean(), 2))

print("\n5. Most common BHK:",
      df["bhk"].mode()[0])

print("\n6. Most common Location:",
      df["location"].mode()[0])

print("\n7. Average Total Sqft:",
      round(df["total_sqft"].mean(), 2))

print("\n8. Total Sqft vs Price Correlation:",
      round(df["total_sqft"].corr(df["price"]), 2))

print("\n" + "=" * 50)
print("EDA PROJECT COMPLETED!")
print("=" * 50)