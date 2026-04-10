import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score


# -------------------------
# LOAD DATA
# -------------------------
df = pd.read_csv("data/cleaned_data.csv")

X = df.drop("target", axis=1)
y = df["target"]

# -------------------------
# SPLIT DATA
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# MODEL + TUNING
# -------------------------
params = {
    "max_depth": [3, 5, 10, None],
    "min_samples_split": [2, 5, 10]
}

model = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    params,
    cv=5
)

model.fit(X_train, y_train)

best_model = model.best_estimator_

# -------------------------
# EVALUATION
# -------------------------
y_pred = best_model.predict(X_test)

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred))

print("\nAccuracy:", accuracy_score(y_test, y_pred))

# -------------------------
# SAVE MODEL
# -------------------------
joblib.dump(best_model, "ml_model/heart_model.pkl")

print("\nModel saved successfully!")
import joblib

joblib.dump(model, "ml_model/heart_model.pkl")