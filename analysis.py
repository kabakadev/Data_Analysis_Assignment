"""
Data Analysis Assignment
Author: <your name>
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# -------------------------------
# Task 1: Load and Explore Dataset
# -------------------------------

# Load Iris dataset from sklearn
iris = load_iris(as_frame=True)
df = iris.frame  # pandas DataFrame

print("Preview of dataset:")
print(df.head(), "\n")

print("Dataset info:")
print(df.info(), "\n")

print("Missing values per column:")
print(df.isnull().sum(), "\n")

# -------------------------------
# Task 2: Basic Data Analysis
# -------------------------------

print("Descriptive statistics:")
print(df.describe(), "\n")

# Group by species (target column)
group_means = df.groupby("target").mean()
group_means.index = iris.target_names  # replace numbers with species names
print("Mean values per species:")
print(group_means, "\n")

# -------------------------------
# Task 3: Data Visualizations
# -------------------------------

# 1. Line chart: Sepal vs Petal length across index
plt.figure(figsize=(8, 5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.plot(df.index, df["petal length (cm)"], label="Petal Length")
plt.title("Line Chart: Sepal vs Petal Length (by Index)")
plt.xlabel("Sample Index")
plt.ylabel("Length (cm)")
plt.legend()
plt.tight_layout()
plt.savefig("line_chart.png")
plt.close()

# 2. Bar chart: average sepal & petal length by species
group_means[["sepal length (cm)", "petal length (cm)"]].plot(kind="bar", figsize=(8, 5))
plt.title("Average Sepal & Petal Length by Species")
plt.ylabel("Length (cm)")
plt.xlabel("Species")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("bar_chart.png")
plt.close()

# 3. Histogram: distribution of petal length
plt.figure(figsize=(8, 5))
plt.hist(df["petal length (cm)"], bins=20, color="skyblue", edgecolor="black")
plt.title("Histogram of Petal Length")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("histogram.png")
plt.close()

# 4. Scatter plot: Sepal length vs Petal length, colored by species
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="sepal length (cm)",
    y="petal length (cm)",
    hue=df["target"].map(lambda x: iris.target_names[x]),
    palette="deep",
)
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.tight_layout()
plt.savefig("scatter_plot.png")
plt.close()

print("All plots saved as PNG files (line_chart.png, bar_chart.png, histogram.png, scatter_plot.png).")
print("\nObservations:")
print("- No missing values in dataset.")
print("- Setosa has the smallest petals, Virginica the largest.")
print("- Histogram shows petal length is bimodal (short vs long).")
print("- Scatter plot shows Setosa is clearly separated from others.")
