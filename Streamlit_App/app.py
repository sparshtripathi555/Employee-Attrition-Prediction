import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os




# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------

st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="📊",
    layout="wide"
)

# -------------------------------------------------
# LOAD MODEL FILES
# -------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
MODEL_DIR = os.path.join(PROJECT_DIR, "Model")



model = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))
features = joblib.load(os.path.join(MODEL_DIR, "features.pkl"))
st.write("Loaded Encoders")
st.write(list(encoders.keys()))

# -------------------------------------------------
# TITLE
# -------------------------------------------------

st.markdown("""
<div class="glass-header">

<h1>📊 Employee Attrition Prediction System</h1>

<p>
Predict whether an employee is likely to leave the organization .
</p>

</div>
""", unsafe_allow_html=True)

st.divider()

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------

st.sidebar.header("Employee Information")
age = st.sidebar.slider("Age",18,60,30)

business_travel = st.sidebar.selectbox(
    "Business Travel",
    [
        "Travel_Rarely",
        "Travel_Frequently",
        "Non-Travel"
    ]
)

daily_rate = st.sidebar.slider(
    "Daily Rate",
    100,
    1500,
    800
)

department = st.sidebar.selectbox(
    "Department",
    [
        "Sales",
        "Research & Development",
        "Human Resources"
    ]
)

distance = st.sidebar.slider(
    "Distance From Home",
    1,
    30,
    5
)

education = st.sidebar.selectbox(
    "Education",
    [1,2,3,4,5]
)

education_field = st.sidebar.selectbox(
    "Education Field",
    [
        "Life Sciences",
        "Medical",
        "Marketing",
        "Technical Degree",
        "Human Resources",
        "Other"
    ]
)

gender = st.sidebar.selectbox(
    "Gender",
    [
        "Male",
        "Female"
    ]
)

job_level = st.sidebar.selectbox(
    "Job Level",
    [1,2,3,4,5]
)

job_role = st.sidebar.selectbox(
    "Job Role",
    [
        "Sales Executive",
        "Research Scientist",
        "Laboratory Technician",
        "Manufacturing Director",
        "Healthcare Representative",
        "Manager",
        "Sales Representative",
        "Research Director",
        "Human Resources"
    ]
)

marital_status = st.sidebar.selectbox(
    "Marital Status",
    [
        "Single",
        "Married",
        "Divorced"
    ]
)

monthly_income = st.sidebar.number_input(
    "Monthly Income",
    1000,
    50000,
    10000
)

monthly_rate = st.sidebar.number_input(
    "Monthly Rate",
    1000,
    30000,
    15000
)

num_companies = st.sidebar.slider(
    "Companies Worked",
    0,
    10,
    2
)

overtime = st.sidebar.selectbox(
    "OverTime",
    [
        "Yes",
        "No"
    ]
)

percent_hike = st.sidebar.slider(
    "Percent Salary Hike",
    10,
    30,
    15
)

performance = st.sidebar.selectbox(
    "Performance Rating",
    [1,2,3,4]
)

relationship = st.sidebar.slider(
    "Relationship Satisfaction",
    1,
    4,
    3
)

stock = st.sidebar.slider(
    "Stock Option Level",
    0,
    3,
    1
)

training = st.sidebar.slider(
    "Training Times Last Year",
    0,
    10,
    3
)

work_life = st.sidebar.slider(
    "Work Life Balance",
    1,
    4,
    3
)

years_company = st.sidebar.slider(
    "Years At Company",
    0,
    40,
    5
)

years_current_role = st.sidebar.slider(
    "Years In Current Role",
    0,
    20,
    4
)

years_since = st.sidebar.slider(
    "Years Since Last Promotion",
    0,
    15,
    2
)

years_manager = st.sidebar.slider(
    "Years With Current Manager",
    0,
    20,
    4
)
job_involvement = st.sidebar.selectbox(
    "Job Involvement",
    [1,2,3,4]
)

job_satisfaction = st.sidebar.selectbox(
    "Job Satisfaction",
    [1,2,3,4]
)

environment_satisfaction = st.sidebar.selectbox(
    "Environment Satisfaction",
    [1,2,3,4]
)

total_working_years = st.sidebar.slider(
    "Total Working Years",
    0,
    40,
    10
)

hourly_rate = st.sidebar.slider(
    "Hourly Rate",
    30,
    100,
    65
)

employee_number = st.sidebar.number_input(
    "Employee Number",
    1,
    9999,
    1001
)

employee_count = 1

standard_hours = 80

over18 = "Y"

stock_option_level = stock
predict = st.button(
    "🔍 Predict Attrition",
    use_container_width=True
)
if predict:
    # ==========================
    # CREATE INPUT DATAFRAME
    # ==========================

    input_data = pd.DataFrame({

        "Age":[age],
        "BusinessTravel":[business_travel],
        "DailyRate":[daily_rate],
        "Department":[department],
        "DistanceFromHome":[distance],
        "Education":[education],
        "EducationField":[education_field],
        "EmployeeCount":[employee_count],
        "EmployeeNumber":[employee_number],
        "EnvironmentSatisfaction":[environment_satisfaction],
        "Gender":[gender],
        "HourlyRate":[hourly_rate],
        "JobInvolvement":[job_involvement],
        "JobLevel":[job_level],
        "JobRole":[job_role],
        "JobSatisfaction":[job_satisfaction],
        "MaritalStatus":[marital_status],
        "MonthlyIncome":[monthly_income],
        "MonthlyRate":[monthly_rate],
        "NumCompaniesWorked":[num_companies],
        "Over18":[over18],
        "OverTime":[overtime],
        "PercentSalaryHike":[percent_hike],
        "PerformanceRating":[performance],
        "RelationshipSatisfaction":[relationship],
        "StandardHours":[standard_hours],
        "StockOptionLevel":[stock_option_level],
        "TotalWorkingYears":[total_working_years],
        "TrainingTimesLastYear":[training],
        "WorkLifeBalance":[work_life],
        "YearsAtCompany":[years_company],
        "YearsInCurrentRole":[years_current_role],
        "YearsSinceLastPromotion":[years_since],
        "YearsWithCurrManager":[years_manager]

    })

       # ==========================
    # SHOW INPUT DATA
    # ==========================

    st.subheader("Employee Data")
    st.dataframe(input_data)

    # ==========================
    # ENCODE CATEGORICAL FEATURES
    # ==========================

    categorical_cols = input_data.select_dtypes(include="object").columns

    for col in categorical_cols:

        if col in encoders:

            try:
                input_data[col] = encoders[col].transform(input_data[col])

            except Exception as e:

                st.error(f"Encoding Error in {col}: {e}")
                st.stop()

        else:

            st.error(f"Encoder not found for {col}")
            st.stop()

    # ==========================
    # ARRANGE FEATURES
    # ==========================

    input_data = input_data[features]

    # ==========================
    # SCALE DATA
    # ==========================

    input_scaled = scaler.transform(input_data)

    # ==========================
    # PREDICTION
    # ==========================

    prediction = model.predict(input_scaled)[0]

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_scaled)[0][1]
    else:
        probability = 0

    # ==========================
    # RESULT
    # ==========================

    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("🚨 Employee is likely to leave the company.")
    else:
        st.success("✅ Employee is likely to stay in the company.")

    st.metric(
        "Attrition Probability",
        f"{probability*100:.2f}%"
    )
    
