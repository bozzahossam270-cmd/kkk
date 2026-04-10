import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

from rule_based_system.expert_system import rule_based_predict


# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv("data/cleaned_data.csv")

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# ML Model (Decision Tree)
# -----------------------------
ml_model = DecisionTreeClassifier(random_state=42)
ml_model.fit(X_train, y_train)

ml_pred = ml_model.predict(X_test)
ml_acc = accuracy_score(y_test, ml_pred)

# -----------------------------
# Rule-Based Predictions
# -----------------------------
rule_preds = []

for i in range(len(X_test)):
    row = X_test.iloc[i]
    pred = rule_based_predict(row)
    
    # تحويل النص لرقم عشان نقارن
    if pred == "High Risk":
        rule_preds.append(1)
    elif pred == "Medium Risk":
        rule_preds.append(1)
    else:
        rule_preds.append(0)

rule_acc = accuracy_score(y_test, rule_preds)

# -----------------------------
# Results
# -----------------------------
print("\n===== MODEL COMPARISON =====\n")

print("ML Model Accuracy:", ml_acc)
print("Rule-Based Accuracy:", rule_acc)

print("\n============================")
print("ML is more accurate but less explainable")
print("Rule-Based is more explainable but less flexible")
print("============================\n")