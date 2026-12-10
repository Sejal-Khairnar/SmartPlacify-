
import pandas as pd

# Step 1: Load the dataset
data = pd.read_csv("dataset/Placement_Data_Full_Class.csv")

print("ORIGINAL DATASET")
print(data.head())

# Step 2: Check missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

# Step 3: Check duplicate records
print("\nDUPLICATE RECORDS")
print(data.duplicated().sum())

# Step 4: Check dataset information
print("\nDATASET INFORMATION")
data.info()

# Step 5: Check placement distribution
print("\nPLACEMENT DISTRIBUTION")
print(data["status"].value_counts())

# Step 6: Calculate placement percentage
print("\nPLACEMENT PERCENTAGE")
print(data["status"].value_counts(normalize=True) * 100)
