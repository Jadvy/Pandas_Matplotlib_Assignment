#!/usr/bin/env python3
"""
Analyzing Data with Pandas and Visualizing Results with Matplotlib
Assignment Solution
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# -----------------------------
# Task 1: Load and Explore the Dataset
# -----------------------------
try:
    # Load iris dataset from sklearn and convert to DataFrame
    iris = load_iris(as_frame=True)
    df = iris.frame
    df['species'] = df['target'].map(dict(enumerate(iris.target_names)))

    print("First 5 rows of dataset:")
    print(df.head(), "\n")

    print("Dataset info:")
    print(df.info(), "\n")

    # Check for missing values
    print("Missing values per column:")
    print(df.isnull().sum(), "\n")

except Exception as e:
    print(f"Error loading dataset: {e}")

# -----------------------------
# Task 2: Basic Data Analysis
# -----------------------------
print("Descriptive statistics:")
print(df.describe(), "\n")

# Group by species and calculate mean of numeric columns
group_means = df.groupby("species").mean(numeric_only=True)
print("Mean values by species:")
print(group_means, "\n")

# Example finding:
print("Observation: Setosa flowers have the shortest petals and Sepal length tends to be longest in Virginica.\n")

# -----------------------------
# Task 3: Data Visualization
# -----------------------------
plt.style.use("seaborn-v0_8")

# 1. Line Chart: Petal length trend (just plot first 30 rows as if time-series)
plt.figure(figsize=(6, 4))
plt.plot(df.index[:30], df["petal length (cm)"][:30], marker='o')
plt.title("Line Chart: Petal Length Trend (first 30 samples)")
plt.xlabel("Sample Index")
plt.ylabel("Petal Length (cm)")
plt.grid(True)
plt.tight_layout()
plt.show()

# 2. Bar Chart: Average petal length by species
plt.figure(figsize=(6, 4))
group_means["petal length (cm)"].plot(kind="bar", color=["skyblue", "salmon", "limegreen"])
plt.title("Bar Chart: Avg Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.tight_layout()
plt.show()

# 3. Histogram: Distribution of sepal width
plt.figure(figsize=(6, 4))
plt.hist(df["sepal width (cm)"], bins=15, color="purple", alpha=0.7, edgecolor="black")
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# 4. Scatter Plot: Sepal length vs petal length
plt.figure(figsize=(6, 4))
for species in df["species"].unique():
    subset = df[df["species"] == species]
    plt.scatter(subset["sepal length (cm)"], subset["petal length (cm)"], label=species)
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.tight_layout()
plt.show()
