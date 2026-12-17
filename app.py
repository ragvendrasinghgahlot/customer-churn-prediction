import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


base_dir = Path(__file__).resolve().parent

st.set_page_config(
    page_title="CustomerChurn",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_model():
    model_path = base_dir / "models" / "churn_model.joblib"
    return joblib.load(model_path)


try:
    model = load_model()
except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


st.title("📊 CustomerChurn")
st.subheader("AI based Customer Churn prediction")
st.write(
    "Analyze customer information and estimate "
    "the likelihood of customer churn using "
    "machine learning."
)
st.divider()


st.header("1. Customer Information")
col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox(
        "Gender",
        ["Male", "Female"],
    )
    senior = st.selectbox(
        "Senior Citizen",
        ["Yes", "No"],
    )

with col2:
    partner = st.selectbox(
        "Partner",
        ["Yes", "No"],
    )
    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"],
    )

with col3:
    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=72,
        value=12,
        step=1,
    )


st.divider()


st.header("2. Service Information")
col1, col2, col3 = st.columns(3)

with col1:
    phone = st.selectbox(
        "Phone Service",
        ["Yes", "No"],
    )
    if phone == "No":
        multiple_lines = "No phone services"
    else:
        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No"],
        )

    internet = st.selectbox(
        "Internet Services",
        ["Fibre optic", "DSL", "No"],
    )


def service_input(label):
    if internet == "No":
        return "No internet service"
    return st.selectbox(
        label,
        ["Yes", "No"],
    )


with col2:
    online_security = service_input("Online Security")
    online_backup = service_input("Online Backup")
    device_protection = service_input("Device Protection")

with col3:
    tech_support = service_input("Tech Support")
    streaming_tv = service_input("Streaming TV")
    streaming_movies = service_input("Streaming Movies")


st.divider()


st.header("3. Billing Information")
col1, col2, col3 = st.columns(3)

with col1:
    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"],
    )
    paperless = st.selectbox(
        "Paper Billing",
        ["Yes", "No"],
    )

with col2:
    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer(Auto)",
            "Credit card(Auto)",
        ],
    )

with col3:
    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0,
        step=1.0,
    )
    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=840.0,
        step=10.0,
    )


encoder = model.named_steps["preprocessor"].named_transformers_["cat"]
categorical_columns = list(encoder.feature_names_in_)
internet_index = categorical_columns.index("InternetService")
internet_categories = encoder.categories_[internet_index]

internet_mapping = {
    "Fibre optic": 0,
    "DSL": 1,
    "No": 2,
}

if all(value in internet_categories for value in internet_mapping):
    internet_value = internet
elif all(value in internet_categories for value in internet_mapping.values()):
    internet_value = internet_mapping[internet]
else:
    st.error("Unexpected Internet service encoding.")
    st.stop()


customer = pd.DataFrame(
    [
        {
            "gender": gender,
            "SeniorCitizen": int(senior == "Yes"),
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet_value,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }
    ]
)


st.divider()

if st.button(
    "Predict Customer Churn",
    type="primary",
    use_container_width=True,
):
    if tenure == 0 and total_charges != 0:
        st.error(
            "Total charges must be zero "
            "when tenure is zero."
        )
    else:
        prediction = model.predict(customer)[0]
        probability = model.predict_proba(customer)[0, 1]

        st.header("Prediction Results")
        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%",
            )

        with col2:
            st.metric(
                "Predicted Class",
                "Churned" if prediction == 1 else "Retained",
            )
            st.progress(float(probability))

            if prediction == 1:
                st.warning(
                    "The model predicts this "
                    "customer is likely to churn."
                )
            else:
                st.success(
                    "The model predicts this "
                    "customer is likely to remain."
                )
                st.caption(
                    "This is a statistical model estimate,"
                    "not a guaranteed future outcome."
                )


st.divider()
st.header("Model Performance")

metrics_path = base_dir / "reports" / "metrics.json"

if metrics_path.exists():
    with open(metrics_path, "r", encoding="utf-8") as file:
        metrics = json.load(file)

    st.write(
        "Selected Model:",
        metrics.get("model", "Original Logistic Regression"),
    )

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        "Accuracy",
        f"{metrics['accuracy']:.2%}",
    )
    col2.metric(
        "Precision",
        f"{metrics['precision']:.2%}",
    )
    col3.metric(
        "Recall",
        f"{metrics['recall']:.2%}",
    )
    col4.metric(
        "F1 Score",
        f"{metrics['f1']:.2%}",
    )
    col5.metric(
        "ROC AUC",
        f"{metrics['roc_auc']:.2%}",
    )
else:
    st.info("Model evaluation report is unavailable")


st.divider()
st.caption(
    "Customer Churn "
    "Machine Learning Portfolio Project"
)
st.caption(
    "Developed using Python, Scikit-Learn "
    "and Streamlit."
)
