
import pandas as pd

# Step 1: Load original dataset
data = pd.read_csv("dataset/Placement_Data_Full_Class.csv")

print("ORIGINAL DATASET SHAPE:")
print(data.shape)

# Step 2: Create a copy
clean_data = data.copy()

# Step 3: Remove unnecessary columns
clean_data = clean_data.drop(columns=["sl_no", "salary"])

# Step 4: Check missing values
print("\nMISSING VALUES AFTER CLEANING:")
print(clean_data.isnull().sum())

# Step 5: Check duplicate records
print("\nDUPLICATE RECORDS:")
print(clean_data.duplicated().sum())

# Step 6: Display cleaned dataset
print("\nCLEANED DATASET:")
print(clean_data.head())

# Step 7: Display final shape
print("\nFINAL DATASET SHAPE:")
print(clean_data.shape)

# Step 8: Save cleaned dataset
clean_data.to_csv(
    "dataset/placement_cleaned.csv",
    index=False
)

print("\nCLEANED DATASET SAVED SUCCESSFULLY!")
