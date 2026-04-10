import pandas as pd
from sklearn.preprocessing import MinMaxScaler


# ---------------------------
# 1) Load Dataset
# ---------------------------
def load_data(path):
    df = pd.read_csv(path)
    return df


# ---------------------------
# 2) Handle Missing Values
# ---------------------------
def clean_data(df):
    df = df.fillna(df.median(numeric_only=True))
    return df


# ---------------------------
# 3) Normalize Features
# ---------------------------
def normalize_data(df):
    scaler = MinMaxScaler()

    feature_cols = df.drop("target", axis=1).columns
    df[feature_cols] = scaler.fit_transform(df[feature_cols])

    return df


# ---------------------------
# 4) Feature Selection
# ---------------------------
def feature_selection(df):
    correlation = df.corr()["target"].sort_values(ascending=False)

    print("\nFeature Correlation With Target:\n")
    print(correlation)

    return correlation


# ---------------------------
# 5) Save Cleaned Data
# ---------------------------
def save_cleaned_data(df):
    df.to_csv("data/cleaned_data.csv", index=False)
    print("\nCleaned data saved successfully!")


# ---------------------------
# Main Execution
# ---------------------------
if __name__ == "__main__":
    df = load_data("data/heart.csv")

    print("Missing Values Before Cleaning:\n")
    print(df.isnull().sum())

    df = clean_data(df)

    print("\nMissing Values After Cleaning:\n")
    print(df.isnull().sum())

    df = normalize_data(df)

    feature_selection(df)

    save_cleaned_data(df)