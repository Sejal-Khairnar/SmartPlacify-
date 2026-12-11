🎓 SmartPlacify 2.0

Student Placement Prediction System

SmartPlacify is a Machine Learning-based web application that predicts student placement outcomes using academic and professional information.

🚀 Features

- Student placement prediction using Machine Learning.
- Interactive student information form.
- Model performance comparison.
- Exploratory Data Analysis (EDA) dashboard.
- Confusion matrix and model evaluation visualizations.
- Downloadable student placement prediction report in PDF format.

🧠 Machine Learning Models

The project compares three classification algorithms:

- Logistic Regression
- Decision Tree
- Random Forest

The best-performing model is saved and used for placement predictions.

🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

📂 Project Structure

SmartPlacify/
├── dataset/
│   ├── app_v2.py
│   ├── best_model.pkl
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── eda_graphs/
│   └── model_evaluation/
├── requirements.txt
├── .gitignore
└── README.md

⚙️ How to Run the Project

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install the required dependencies:

pip install -r requirements.txt

4. Run the Streamlit application:

streamlit run dataset/app_v2.py

📊 Dataset

The project uses a student placement dataset containing academic performance, work experience, employability test scores, and MBA information.

⚠️ Disclaimer

Predictions are estimates based on historical training data. They are not guarantees of actual student placement outcomes.

👩‍💻 Project

SmartPlacify 2.0 – Machine Learning Project

---

## 📸 Project Screenshots

### 🏠 Home Page
![SmartPlacify Home](screenshots/home.png)

### 🎯 Student Placement Prediction
![Placement Prediction](screenshots/prediction.png)

### 📊 Analytics Dashboard
![Analytics Dashboard](screenshots/dashboard.png)