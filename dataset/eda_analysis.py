
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set graph style
sns.set_theme(style="whitegrid")

# Create folder to save graphs
os.makedirs("dataset/eda_graphs", exist_ok=True)

# Load cleaned dataset
data = pd.read_csv("dataset/placement_cleaned.csv")

print("DATASET LOADED SUCCESSFULLY")
print(data.head())

# --------------------------------
# GRAPH 1: PLACEMENT DISTRIBUTION
# --------------------------------

plt.figure(figsize=(7, 5))

placement_counts = data["status"].value_counts()

plt.pie(
    placement_counts,
    labels=placement_counts.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Student Placement Distribution")
plt.savefig("dataset/eda_graphs/placement_distribution.png")
plt.show()

# --------------------------------
# GRAPH 2: ACADEMIC PERFORMANCE
# --------------------------------

academic_columns = ["ssc_p", "hsc_p", "degree_p", "mba_p"]

academic_data = data.melt(
    id_vars="status",
    value_vars=academic_columns,
    var_name="Academic Level",
    value_name="Percentage"
)

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=academic_data,
    x="Academic Level",
    y="Percentage",
    hue="status"
)

plt.title("Academic Performance vs Placement")
plt.savefig("dataset/eda_graphs/academic_performance.png")
plt.show()

# --------------------------------
# GRAPH 3: WORK EXPERIENCE
# --------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(
    data=data,
    x="workex",
    hue="status"
)

plt.title("Work Experience vs Placement")
plt.xlabel("Work Experience")
plt.ylabel("Number of Students")

plt.savefig("dataset/eda_graphs/work_experience.png")
plt.show()

# --------------------------------
# GRAPH 4: EMPLOYABILITY TEST SCORE
# --------------------------------

plt.figure(figsize=(7, 5))

sns.boxplot(
    data=data,
    x="status",
    y="etest_p"
)

plt.title("Employability Test Score vs Placement")
plt.xlabel("Placement Status")
plt.ylabel("Employability Test Score")

plt.savefig("dataset/eda_graphs/etest_score.png")
plt.show()

# --------------------------------
# GRAPH 5: CORRELATION HEATMAP
# --------------------------------

numeric_data = data.select_dtypes(include="number").copy()

numeric_data["placement_encoded"] = (
    data["status"].map({"Not Placed": 0, "Placed": 1})
)

plt.figure(figsize=(10, 7))

sns.heatmap(
    numeric_data.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Student Placement Correlation Heatmap")

plt.savefig("dataset/eda_graphs/correlation_heatmap.png")
plt.show()

print("\nALL FIVE EDA GRAPHS CREATED SUCCESSFULLY!")