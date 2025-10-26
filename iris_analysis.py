# ----------------------------------------------------------
# Assignment: Data Loading, Analysis, and Visualization
# Dataset: Iris (from sklearn)
# Libraries: pandas, matplotlib, seaborn
# ----------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ----------------------------------------------------------
# Task 1: Load and Explore the Dataset
# ----------------------------------------------------------

try:
    # Load Iris dataset from sklearn
    iris = load_iris()

    # Convert to a pandas DataFrame
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

    # Display first few rows
    print("✅ First 5 Rows of the Dataset:")
    print(df.head())

    # Check data structure
    print("\n📊 Dataset Info:")
    print(df.info())

    # Check for missing values
    print("\n🔍 Missing Values:")
    print(df.isnull().sum())

    # Clean dataset (fill or drop missing values)
    # Iris dataset has no missing values, but let's include an example:
    df = df.dropna()  # if any existed
    print("\n✅ Data cleaned successfully (no missing values).")

except FileNotFoundError:
    print("❌ Error: Dataset file not found.")
except Exception as e:
    print(f"❌ An unexpected error occurred: {e}")

# ----------------------------------------------------------
# Task 2: Basic Data Analysis
# ----------------------------------------------------------

# Basic statistics
print("\n📈 Basic Statistics:")
print(df.describe())

# Grouping: mean petal length by species
grouped_mean = df.groupby('species')['petal length (cm)'].mean()
print("\n🌸 Average Petal Length by Species:")
print(grouped_mean)

# Identify patterns
print("\n💡 Observations:")
print("1. Petal length increases across species (setosa < versicolor < virginica).")
print("2. Sepal dimensions vary less distinctly across species compared to petal dimensions.")
print("3. No missing values detected — clean dataset ready for modeling or visualization.")

# ----------------------------------------------------------
# Task 3: Data Visualization
# ----------------------------------------------------------

sns.set(style="whitegrid")

# 1️⃣ Line chart: Simulate a trend (cumulative mean of petal length)
plt.figure(figsize=(8, 5))
plt.plot(df['petal length (cm)'].expanding().mean(), color='purple')
plt.title("Trend of Cumulative Mean Petal Length")
plt.xlabel("Sample Index")
plt.ylabel("Cumulative Mean (cm)")
plt.grid(True)
plt.show()

# 2️⃣ Bar chart: Average petal length per species
plt.figure(figsize=(6, 4))
sns.barplot(x='species', y='petal length (cm)', data=df, palette='Set2')
plt.title("Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3️⃣ Histogram: Distribution of sepal width
plt.figure(figsize=(6, 4))
plt.hist(df['sepal width (cm)'], bins=15, color='skyblue', edgecolor='black')
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4️⃣ Scatter plot: Sepal Length vs. Petal Length
plt.figure(figsize=(6, 5))
sns.scatterplot(
    x='sepal length (cm)', 
    y='petal length (cm)', 
    hue='species', 
    data=df, 
    palette='viridis'
)
plt.title("Sepal Length vs. Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# ----------------------------------------------------------
# Findings / Observations
# ----------------------------------------------------------
"""
✅ Final Findings:

1. Iris dataset contains 150 flower samples across 3 species: setosa, versicolor, virginica.
2. Petal-related features (length and width) clearly distinguish species groups.
3. Positive correlation observed between petal length and sepal length.
4. No missing values or anomalies found — dataset is clean and balanced.
5. Visualizations confirm distinct separation between species clusters.
"""
