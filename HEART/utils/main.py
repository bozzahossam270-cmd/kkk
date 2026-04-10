import pandas as pd

#
df = pd.read_csv("data/heart.csv")

#
print("First 5 rows:")
print(df.head())

# 
print("\nColumns:")
print(df.columns)


print("\nInfo:")
print(df.info())
