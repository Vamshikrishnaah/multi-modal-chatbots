# -*- coding: utf-8 -*-

import json
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load metadata (handle UTF-8 BOM safely)
metadata_path = "data/amazon_fashion/metadata.json"
with open(metadata_path, "r", encoding="utf-8-sig") as f:
    data = json.load(f)

df = pd.DataFrame(data)

# Create output directory
os.makedirs("notebooks/outputs", exist_ok=True)

# -------------------------------
# TABLE 1: Category Distribution
# -------------------------------
category_counts = df["category"].value_counts().reset_index()
category_counts.columns = ["Category", "Count"]

print("\nCategory Distribution Table:")
print(category_counts)

category_counts.to_csv(
    "notebooks/outputs/category_distribution.csv",
    index=False,
    encoding="utf-8"
)

plt.figure()
plt.bar(category_counts["Category"], category_counts["Count"])
plt.title("Product Category Distribution")
plt.xlabel("Category")
plt.ylabel("Number of Products")
plt.tight_layout()
plt.savefig("notebooks/outputs/category_distribution.png")
plt.close()

# -------------------------------
# TABLE 2: Gender Distribution
# -------------------------------
gender_counts = df["gender"].value_counts().reset_index()
gender_counts.columns = ["Gender", "Count"]

print("\nGender Distribution Table:")
print(gender_counts)

gender_counts.to_csv(
    "notebooks/outputs/gender_distribution.csv",
    index=False,
    encoding="utf-8"
)

plt.figure()
plt.bar(gender_counts["Gender"], gender_counts["Count"])
plt.title("Gender Distribution of Products")
plt.xlabel("Gender")
plt.ylabel("Number of Products")
plt.tight_layout()
plt.savefig("notebooks/outputs/gender_distribution.png")
plt.close()

# -------------------------------
# TABLE 3: Price Statistics
# -------------------------------
df["price_numeric"] = df["price"].astype(float)

price_stats = df.groupby("category")["price_numeric"].agg(
    ["mean", "min", "max"]
).reset_index()

price_stats.columns = [
    "Category",
    "Average Price",
    "Min Price",
    "Max Price"
]

print("\nPrice Statistics Table:")
print(price_stats)

price_stats.to_csv(
    "notebooks/outputs/price_statistics.csv",
    index=False,
    encoding="utf-8"
)

print("\nEvaluation outputs saved to notebooks/outputs/")
