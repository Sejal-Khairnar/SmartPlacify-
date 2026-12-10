
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path
from io import BytesIO
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="SmartPlacify 2.0",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "best_model.pkl"
FEATURE_PATH = BASE_DIR / "X_encoded.csv"
DATA_PATH = BASE_DIR / "placement_cleaned.csv"

# =====================================================
# 2. LOAD MODEL AND DATA
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_features():
    return list(pd.read_csv(FEATURE_PATH).columns)

@st.cache_data
def load_training_data():
    return pd.read_csv(DATA_PATH)

try:
    model = load_model()
    feature_columns = load_features()
    training_data = load_training_data()

    if "status" not in training_data.columns:
        st.error("The status column is missing from placement_cleaned.csv.")
        st.stop()

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()

# =====================================================
# 3. PDF REPORT GENERATION
# =====================================================

def generate_pdf_report(result):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=24,
        textColor=colors.HexColor("#3546A5"),
        alignment=TA_CENTER,
        spaceAfter=10
    )

    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=11,
        alignment=TA_CENTER,
        textColor=colors.grey,
        spaceAfter=20
    )

    story = []

    story.append(
        Paragraph("SmartPlacify", title_style)
    )

    story.append(
        Paragraph(
            "Student Placement Prediction Report",
            subtitle_style
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph("Prediction Summary", styles["Heading2"])
    )

    status = (
        "PLACED"
        if result["is_placed"]
        else "NOT PLACED"
    )

    confidence = result["confidence"]

    summary_data = [
        ["Prediction Status", status],
        [
            "Model-estimated Confidence",
            f"{confidence:.2f}%" if confidence is not None
            else "Not available"
        ],
        [
            "Report Generated",
            datetime.now().strftime("%d-%m-%Y %H:%M")
        ]
    ]

    summary_table = Table(
        summary_data,
        colWidths=[210, 250]
    )

    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1),
         colors.HexColor("#E8ECFF")),
        ("TEXTCOLOR", (0, 0), (0, -1),
         colors.HexColor("#27377F")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    story.append(summary_table)
    story.append(Spacer(1, 22))

    story.append(
        Paragraph("Student Information", styles["Heading2"])
    )

    student_data = [["Information", "Value"]]

    for key, value in result["details"].items():
        student_data.append([
            str(key).replace("_", " ").title(),
            str(value)
        ])

    student_table = Table(
        student_data,
        colWidths=[210, 250],
        repeatRows=1
    )

    student_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#3546A5")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F1F3FA")])
    ]))

    story.append(student_table)
    story.append(Spacer(1, 22))

    story.append(
        Paragraph("Important Note", styles["Heading2"])
    )

    story.append(
        Paragraph(
            "This report contains a machine learning estimate "
            "based on historical training data. It is not a "
            "guarantee of actual student placement.",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Generated by SmartPlacify 2.0 | Machine Learning Project",
            subtitle_style
        )
    )

    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()

# =====================================================
# 4. NAVIGATION
# =====================================================

def go_to_page(page_name):
    st.session_state.page = page_name

if "page" not in st.session_state:
    st.session_state.page = "Home"

# =====================================================
# 5. CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1220;
    color: #F8FAFC;
}

[data-testid="stSidebar"] {
    background-color: #111C30;
    border-right: 1px solid #263550;
}

[data-testid="stSidebar"] * {
    color: #F8FAFC;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #8B9CFF;
}

.subtitle {
    color: #AAB7CC;
    font-size: 17px;
}

.hero-card {
    background: linear-gradient(120deg, #17294A, #30265D);
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #46517B;
    margin: 20px 0;
}

.hero-card h2 {
    color: white;
    font-size: 30px;
}

.hero-card p {
    color: #D3D9ED;
    line-height: 1.7;
}

.info-card {
    background-color: #17243A;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #293B58;
    min-height: 145px;
}

.info-card h3 {
    color: #A5B4FC;
}

.info-card p {
    color: #C5D0E0;
    line-height: 1.6;
}

.result-card {
    padding: 25px;
    border-radius: 16px;
    text-align: center;
    margin: 15px 0;
}

.placed-card {
    background: linear-gradient(120deg, #123D35, #17634D);
    border: 1px solid #36A987;
}

.not-placed-card {
    background: linear-gradient(120deg, #49252D, #71333D);
    border: 1px solid #C66B7B;
}

.result-card h2 {
    color: white;
}

.result-card p {
    color: #F1F5F9;
}

.stButton > button {
    background-color: #6575E8;
    color: white;
    border-radius: 9px;
    border: none;
    font-weight: 600;
    padding: 10px 18px;
}

.stButton > button:hover {
    background-color: #8290FF;
    color: white;
}

[data-testid="stMetric"] {
    background-color: #17243A;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #293B58;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# 6. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown("# 🎓 SmartPlacify")

    st.caption("STUDENT PLACEMENT SYSTEM")

    st.divider()

    st.radio(
        "NAVIGATION",
        [
            "Home",
            "Predict Placement",
            "Analytics Dashboard",
            "About Project"
        ],
        key="page"
    )

    st.divider()

    st.caption("Machine Learning Project")
    st.caption("SmartPlacify 2.0")

# =====================================================
# 7. HOME PAGE
# =====================================================

if st.session_state.page == "Home":

    st.markdown(
        '<div class="main-title">SmartPlacify</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Student Placement Prediction System'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
<div class="hero-card">
<h2>Welcome to SmartPlacify 2.0 🚀</h2>
<p>
Make smarter placement predictions using Machine Learning.
Analyse student academic performance and explore placement
insights through an interactive dashboard.
</p>
</div>
""", unsafe_allow_html=True)

    st.subheader("Explore SmartPlacify")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
<div class="info-card">
<h3>🎯 Placement Prediction</h3>
<p>
Enter student academic and professional details
to generate a placement prediction.
</p>
</div>
""", unsafe_allow_html=True)

        st.write("")

        st.button(
            "Go to Prediction",
            use_container_width=True,
            on_click=go_to_page,
            args=("Predict Placement",)
        )

    with col2:

        st.markdown("""
<div class="info-card">
<h3>📊 Analytics Dashboard</h3>
<p>
Explore model performance, data analysis
and machine learning evaluation graphs.
</p>
</div>
""", unsafe_allow_html=True)

        st.write("")

        st.button(
            "View Analytics",
            use_container_width=True,
            on_click=go_to_page,
            args=("Analytics Dashboard",)
        )

    st.write("")

    st.subheader("Project Overview")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("ML Models", "3")

    with c2:
        st.metric("Dataset Records", len(training_data))

    with c3:
        st.metric("Project Type", "Machine Learning")

# =====================================================
# 8. PREDICTION PAGE
# =====================================================

elif st.session_state.page == "Predict Placement":

    st.title("🎯 Student Placement Prediction")

    st.write(
        "Enter the student's academic and professional information."
    )

    with st.form("student_prediction_form"):

        st.subheader("📚 Academic Information")

        col1, col2 = st.columns(2)

        with col1:

            gender = st.selectbox(
                "Gender",
                ["M", "F"]
            )

            ssc_p = st.number_input(
                "SSC Percentage",
                min_value=0.0,
                max_value=100.0,
                value=70.0
            )

            ssc_b = st.selectbox(
                "SSC Board",
                ["Central", "Others"]
            )

            hsc_p = st.number_input(
                "HSC Percentage",
                min_value=0.0,
                max_value=100.0,
                value=70.0
            )

            hsc_b = st.selectbox(
                "HSC Board",
                ["Central", "Others"]
            )

        with col2:

            hsc_s = st.selectbox(
                "HSC Stream",
                ["Commerce", "Science", "Arts"]
            )

            degree_p = st.number_input(
                "Degree Percentage",
                min_value=0.0,
                max_value=100.0,
                value=70.0
            )

            degree_t = st.selectbox(
                "Degree Type",
                ["Sci&Tech", "Comm&Mgmt", "Others"]
            )

        st.divider()

        st.subheader("💼 Professional Information")

        workex = st.selectbox(
            "Work Experience",
            ["Yes", "No"]
        )

        etest_p = st.number_input(
            "Employability Test Percentage",
            min_value=0.0,
            max_value=100.0,
            value=70.0
        )

        st.divider()

        st.subheader("🎓 MBA Information")

        specialisation = st.selectbox(
            "MBA Specialisation",
            ["Mkt&HR", "Mkt&Fin"]
        )

        mba_p = st.number_input(
            "MBA Percentage",
            min_value=0.0,
            max_value=100.0,
            value=65.0
        )

        submit = st.form_submit_button(
            "🔍 Predict Placement",
            use_container_width=True
        )

    # =================================================
    # 9. MODEL PREDICTION
    # =================================================

    if submit:

        try:

            input_data = pd.DataFrame([{
                "gender": gender,
                "ssc_p": ssc_p,
                "ssc_b": ssc_b,
                "hsc_p": hsc_p,
                "hsc_b": hsc_b,
                "hsc_s": hsc_s,
                "degree_p": degree_p,
                "degree_t": degree_t,
                "workex": workex,
                "etest_p": etest_p,
                "specialisation": specialisation,
                "mba_p": mba_p
            }])

            training_raw = training_data.drop(
                columns=["status"]
            )

            combined_data = pd.concat(
                [training_raw, input_data],
                ignore_index=True
            )

            combined_encoded = pd.get_dummies(
                combined_data,
                drop_first=True,
                dtype=int
            )

            encoded_input = combined_encoded.tail(1).reindex(
                columns=feature_columns,
                fill_value=0
            )

            prediction = model.predict(encoded_input)[0]

            is_placed = str(prediction).strip().lower() in [
                "placed", "1", "true"
            ]

            confidence = None

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    encoded_input
                )[0]

                confidence = float(max(probabilities) * 100)

            st.session_state["last_prediction"] = {
                "details": input_data.iloc[0].to_dict(),
                "prediction": str(prediction),
                "is_placed": is_placed,
                "confidence": confidence
            }

        except Exception as e:

            st.error(f"Prediction error: {e}")

    # =================================================
    # 10. PROFESSIONAL PREDICTION RESULT
    # =================================================

    result = st.session_state.get("last_prediction")

    if result is not None:

        st.divider()

        st.header("📊 Placement Assessment Report")

        if result["is_placed"]:

            st.markdown("""
<div class="result-card placed-card">
<h2>🎉 PLACED</h2>
<p>The student is predicted to be placed.</p>
</div>
""", unsafe_allow_html=True)

        else:

            st.markdown("""
<div class="result-card not-placed-card">
<h2>NOT PLACED</h2>
<p>The student is predicted not to be placed.</p>
</div>
""", unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Prediction Status",
                "PLACED" if result["is_placed"] else "NOT PLACED"
            )

        with col2:

            if result["confidence"] is not None:

                st.metric(
                    "Model-estimated Confidence",
                    f'{result["confidence"]:.2f}%'
                )

            else:

                st.metric(
                    "Model-estimated Confidence",
                    "Unavailable"
                )

        if result["confidence"] is not None:

            st.progress(
                result["confidence"] / 100
            )

        st.divider()

        st.subheader("👩‍🎓 Student Details")

        details_df = pd.DataFrame(
            list(result["details"].items()),
            columns=["Information", "Value"]
        )

        st.dataframe(
            details_df,
            width="stretch",
            hide_index=True
        )

        st.info(
            "This prediction is an estimate based on historical "
            "training data, not a guarantee of actual placement."
        )

        st.divider()

        st.subheader("📄 Download Placement Report")

        try:

            pdf_file = generate_pdf_report(result)

            st.download_button(
                label="⬇️ Download Placement Report (PDF)",
                data=pdf_file,
                file_name="SmartPlacify_Placement_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )

        except Exception as e:

            st.error(f"Unable to generate PDF: {e}")

# =====================================================
# 11. ANALYTICS DASHBOARD
# =====================================================

elif st.session_state.page == "Analytics Dashboard":

    st.title("📊 Analytics Dashboard")

    st.subheader("Model Performance Comparison")

    comparison_path = BASE_DIR / "model_comparison.csv"

    if comparison_path.exists():

        comparison = pd.read_csv(comparison_path)

        st.dataframe(
            comparison,
            width="stretch",
            hide_index=True
        )

    else:

        st.warning("Model comparison file not found.")

    # EDA GRAPHS

    st.subheader("Exploratory Data Analysis")

    eda_images = [
        ("Academic Performance", "academic_performance.png"),
        ("Correlation Heatmap", "correlation_heatmap.png"),
        ("Employability Test Score", "etest_score.png"),
        ("Placement Distribution", "placement_distribution.png"),
        ("Work Experience", "work_experience.png")
    ]

    for title, filename in eda_images:

        image_path = BASE_DIR / "eda_graphs" / filename

        if image_path.exists():

            st.markdown(f"### {title}")

            st.image(
                str(image_path),
                width="stretch"
            )

    # MODEL EVALUATION

    st.subheader("Model Evaluation")

    evaluation_images = [
        ("Confusion Matrix", "confusion_matrix.png"),
        ("Actual vs Predicted", "actual_vs_predicted.png")
    ]

    for title, filename in evaluation_images:

        image_path = BASE_DIR / "model_evaluation" / filename

        if image_path.exists():

            st.markdown(f"### {title}")

            st.image(
                str(image_path),
                width="stretch"
            )

# =====================================================
# 12. ABOUT PROJECT
# =====================================================

elif st.session_state.page == "About Project":

    st.title("ℹ️ About SmartPlacify")

    st.write("""
SmartPlacify is a Machine Learning-based Student Placement
Prediction System.

It analyses academic and professional information to estimate
student placement outcomes.
""")

    st.subheader("Technologies Used")

    st.markdown("""
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Joblib
- ReportLab
""")

    st.subheader("Machine Learning Models")

    st.markdown("""
- Logistic Regression
- Decision Tree
- Random Forest
""")

# =====================================================
# 13. FOOTER
# =====================================================

st.divider()

st.markdown(
    "<center>SmartPlacify 2.0 | Student Placement Prediction System</center>",
    unsafe_allow_html=True
)