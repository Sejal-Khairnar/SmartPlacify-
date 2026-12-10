
import pandas as pd

# Load cleaned dataset
data = pd.read_csv("dataset/placement_cleaned.csv")

# Separate input features and target
X = data.drop("status", axis=1)
y = data["status"]

print("INPUT FEATURES:")
print(X.head())

print("\nTARGET VALUES:")
print(y.head())

# Convert categorical columns into numerical columns
X_encoded = pd.get_dummies(X, drop_first=True, dtype=int)

print("\nENCODED DATA:")
print(X_encoded.head())

# Display final dimensions
print("\nFEATURE SHAPE:")
print(X_encoded.shape)

print("\nTARGET SHAPE:")
print(y.shape)

# Save encoded features and target
X_encoded.to_csv("dataset/X_encoded.csv", index=False)
y.to_csv("dataset/y_target.csv", index=False)

print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY!")
