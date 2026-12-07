import streamlit as st
import requests

# Adresse de l'API FastAPI
API_URL = "http://127.0.0.1:8001"

# Configuration de la page
st.set_page_config(
    page_title="Churn Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("Bank Customer Churn Prediction")
st.write(
    "Enter customer information to predict whether "
    "the customer will leave the bank."
)

# Vérification de l'état de l'API
st.sidebar.title("API Status")

try:
    response = requests.get(
        f"{API_URL}/docs",
        timeout=3
    )

    if response.status_code == 200:
        st.sidebar.success("API is online")
    else:
        st.sidebar.error("API is not responding correctly")

except requests.exceptions.RequestException:
    st.sidebar.error("API is offline")


# Formulaire
with st.form("prediction_form"):

    st.subheader("Customer Information")

    CreditScore = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=850,
        value=650
    )

    Geography = st.selectbox(
        "Geography",
        ["France", "Germany", "Spain"]
    )

    Gender = st.selectbox(
        "Gender",
        ["Female", "Male"]
    )

    Age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=35
    )

    Tenure = st.number_input(
        "Tenure",
        min_value=0,
        max_value=10,
        value=5
    )

    Balance = st.number_input(
        "Balance",
        min_value=0.0,
        value=75000.0
    )

    NumOfProducts = st.number_input(
        "Number of Products",
        min_value=1,
        max_value=4,
        value=2
    )

    HasCrCard = st.selectbox(
        "Has Credit Card",
        [0, 1]
    )

    IsActiveMember = st.selectbox(
        "Is Active Member",
        [0, 1]
    )

    EstimatedSalary = st.number_input(
        "Estimated Salary",
        min_value=0.0,
        value=80000.0
    )

    submitted = st.form_submit_button("Predict Churn")


# Envoyer les données uniquement après le clic
if submitted:

    data = {
        "CreditScore": CreditScore,
        "Geography": Geography,
        "Gender": Gender,
        "Age": Age,
        "Tenure": Tenure,
        "Balance": Balance,
        "NumOfProducts": NumOfProducts,
        "HasCrCard": HasCrCard,
        "IsActiveMember": IsActiveMember,
        "EstimatedSalary": EstimatedSalary
    }

    try:
        with st.spinner("Making prediction..."):

            response = requests.post(
                f"{API_URL}/predict",
                json=data,
                timeout=10
            )

        if response.status_code == 200:

            prediction = response.json()["prediction"]

            # Convertir la prédiction en texte
            if str(prediction).strip().lower() in ["1", "churn"]:
                result = "Churn"
                st.error(
                    "The customer is likely to leave the bank."
                )
            else:
                result = "Not Churn"
                st.success(
                    "The customer is likely to stay with the bank."
                )

            st.metric("Prediction", result)

        elif response.status_code == 422:
            st.error(
                "Invalid input data. Check the API schema."
            )

        else:
            st.error(f"API error: {response.status_code}")
            st.write(response.text)

    except requests.exceptions.RequestException as e:
        st.error("Unable to connect to the FastAPI server.")
        st.write(str(e))
