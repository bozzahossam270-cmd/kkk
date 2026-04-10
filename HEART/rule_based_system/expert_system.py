import pandas as pd


class HeartRuleSystem:

    def __init__(self):
        self.rules = []

    # -------------------------
    # RULE ENGINE
    # -------------------------
    def predict(self, row):
        score = 0
        reasons = []

        # Rule 1
        if row["age"] > 55:
            score += 1
            reasons.append("High age")

        # Rule 2
        if row["chol"] > 240:
            score += 1
            reasons.append("High cholesterol")

        # Rule 3
        if row["trestbps"] > 140:
            score += 1
            reasons.append("High blood pressure")

        # Rule 4
        if row["thalach"] < 120:
            score += 1
            reasons.append("Low heart rate")

        # Rule 5
        if row["cp"] >= 3:
            score += 1
            reasons.append("Chest pain")

        # Rule 6
        if row["exang"] == 1:
            score += 1
            reasons.append("Exercise angina")

        # Rule 7
        if row["age"] > 60 and row["chol"] > 240:
            score += 1
            reasons.append("Age + Cholesterol risk")

        # Rule 8
        if row["trestbps"] > 160:
            score += 1
            reasons.append("Severe BP")

        # Rule 9
        if row["thalach"] < 100:
            score += 1
            reasons.append("Very low heart rate")

        # Rule 10
        if row["cp"] == 0:
            score -= 1
            reasons.append("No chest pain (low risk)")

        # -------------------------
        # DECISION
        # -------------------------
        if score >= 5:
            risk = "High Risk"
        elif score >= 3:
            risk = "Medium Risk"
        else:
            risk = "Low Risk"

        return risk, reasons


# -------------------------
# RUN SYSTEM (USER INPUT + TEST)
# -------------------------
if __name__ == "__main__":

    df = pd.read_csv("data/heart.csv")

    model = HeartRuleSystem()

    sample = df.iloc[0]

    risk, reasons = model.predict(sample)

    print("\n=== RULE BASED RESULT ===")
    print("Risk:", risk)
    print("Reasons:", reasons)