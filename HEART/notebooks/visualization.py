import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier


# ---------------------------
# Load Cleaned Data
# ---------------------------
df = pd.read_csv("data/cleaned_data.csv")


# ---------------------------
# 1) Statistical Summary
# ---------------------------
print("Statistical Summary:\n")
print(df.describe())


# ---------------------------
# 2) Correlation Heatmap
# ---------------------------
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()


# ---------------------------
# 3) Histograms
# ---------------------------
df.hist(figsize=(15, 10), bins=20)
plt.suptitle("Feature Distributions")
plt.tight_layout()
plt.show()

# 4) Boxplots

plt.figure(figsize=(15, 8))
sns.boxplot(data=df)
plt.xticks(rotation=45)
plt.title("Boxplots for All Features")
plt.tight_layout()
plt.show()


# ---------------------------
# 5) Feature Importance Plot
# ---------------------------
X = df.drop("target", axis=1)
y = df["target"]

model = DecisionTreeClassifier()
model.fit(X, y)

importance = model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(data=importance_df, x="Importance", y="Feature")
plt.title("Feature Importance")
plt.tight_layout()
plt.show()