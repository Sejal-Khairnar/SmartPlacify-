
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# Load encoded dataset
X = pd.read_csv("dataset/X_encoded.csv")
y = pd.read_csv("dataset/y_target.csv").squeeze("columns")

# Remove unnecessary index columns
X = X.loc[:, ~X.columns.str.startswith("Unnamed:")]

# Split data using the same settings as model training
stratify_value = y if y.value_counts().min() >= 2 else None

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=stratify_value
)

# Load the trained model
model = joblib.load("dataset/best_model.pkl")

# Make predictions
y_pred = model.predict(X_test)

# Create output folder
os.makedirs("dataset/model_evaluation", exist_ok=True)

# 1. Model accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("--------------------------")
print("Model Accuracy:", round(accuracy * 100, 2), "%")

# 2. Classification report
print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

# Save classification report
report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    "dataset/model_evaluation/classification_report.csv"
)

# 3. Confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nCONFUSION MATRIX")
print(cm)

disp = ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    cmap="Blues"
)

plt.title("Student Placement Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "dataset/model_evaluation/confusion_matrix.png"
)
plt.close()

# 4. Actual vs predicted results
comparison = pd.DataFrame({
    "Actual Placement": y_test.values,
    "Predicted Placement": y_pred
})

comparison.to_csv(
    "dataset/model_evaluation/actual_vs_predicted.csv",
    index=False
)

comparison_counts = pd.DataFrame({
    "Actual": y_test.value_counts(),
    "Predicted": pd.Series(y_pred).value_counts()
}).fillna(0)

comparison_counts.plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Actual vs Predicted Placement")
plt.xlabel("Placement Status")
plt.ylabel("Number of Students")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "dataset/model_evaluation/actual_vs_predicted.png"
)
plt.close()

print("\nEVALUATION FILES SAVED SUCCESSFULLY!")
print("MODEL EVALUATION COMPLETED!")
