import pandas as pd
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("data/heart.csv")

X = df.drop("target", axis=1)
y = df["target"]

model = DecisionTreeClassifier()
model.fit(X, y)

importances = model.feature_importances_

for col, imp in zip(X.columns, importances):
    print(col, ":", imp)
