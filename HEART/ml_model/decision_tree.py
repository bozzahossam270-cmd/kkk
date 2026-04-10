import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# تحميل الداتا
df = pd.read_csv("data/heart.csv")

# فصل features و target
X = df.drop("target", axis=1)
y = df["target"]

# تقسيم الداتا
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# إنشاء الموديل
model = DecisionTreeClassifier()

# تدريب الموديل
model.fit(X_train, y_train)

# التوقع
y_pred = model.predict(X_test)

# النتائج
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nReport:\n", classification_report(y_test, y_pred))
