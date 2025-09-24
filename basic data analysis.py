# Assignment: Data Analysis and Visualization with Pandas & Matplotlib

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# -------------------------------
# Task 1: Load and Explore Dataset
# -------------------------------

# Load the Iris dataset directly from sklearn
iris = load_iris(as_frame=True)
df = iris.frame   # Convert to DataFrame

# Display first few rows
print("First 5 rows of the dataset:")
print(df.head())

# Check dataset structure
print("\nDataset info:")
print(df.info())

print("\nMissing values in each column:")
print(df.isnull().sum())

# No missing values in Iris dataset, but if there were:
df = df.dropna()   # or df.fillna(...)

# -------------------------------
# Task 2: Basic Data Analysis
# -------------------------------

# Basic statistics
print("\nSummary statistics:")
print(df.describe())

# Group by species and compute mean
group_means = df.groupby("target").mean()
print("\nMean values grouped by species (target):")
print(group_means)

# Rename target values for clarity
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

# -------------------------------
# Task 3: Data Visualization
# -------------------------------

# Line chart - trends over rows (using sepal length as example)
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.title("Sepal Length Trend Over Index")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# Bar chart - average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None)
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# Histogram - distribution of sepal width
plt.figure(figsize=(8,5))
plt.hist(df["sepal width (cm)"], bins=15, edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# Scatter plot - sepal length vs petal length
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()

# -------------------------------
# Findings / Observations
# -------------------------------

print("""
Observations:
1. Setosa species generally has smaller petal length compared to Versicolor and Virginica.
2. Sepal width distribution is fairly normal but slightly skewed.
3. Sepal length shows an upward trend across index values (not time-based, but row order).
4. Scatter plot clearly separates Setosa from the other two species based on petal length.
""")
