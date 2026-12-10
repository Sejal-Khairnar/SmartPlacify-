
import pandas as pd

# Load the dataset
data = pd.read_csv("dataset/Placement_Data_Full_Class.csv")

# Display first five records
print("FIRST FIVE RECORDS")
print(data.head())

# Display total rows and columns
print("\nDATASET SHAPE")
print(data.shape)

# Display column names
print("\nCOLUMN NAMES")
print(data.columns.tolist())

# Display information about the dataset
print("\nDATASET INFORMATION")
print(data.info())

# Check missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

# Check placement distribution
print("\nPLACEMENT STATUS")
print(data["status"].value_counts())
