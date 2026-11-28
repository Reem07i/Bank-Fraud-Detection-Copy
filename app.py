
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("fraud_detection_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔐",
    layout="wide"
)

# Application title
st.title("🔐 Bank Fraud Detection System")
st.write(
    "An AI-based application that predicts whether "
    "a banking transaction is fraudulent or legitimate."
)

st.info(
    "This application is a machine learning prototype "
    "developed for academic purposes."
)

st.divider()

# Input form
st.header("Enter Transaction Details")

with st.form("fraud_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Account Information")

        account_type = st.selectbox(
            "Account Type",
            ['Salary', 'Savings', 'NRI', 'Current', 'Fixed Deposit']
        )

        account_balance = st.number_input(
            "Account Balance",
            min_value=500.0,
            max_value=5000000.0,
            value=36434.315
        )

        credit_score = st.number_input(
            "Credit Score",
            min_value=300,
            max_value=899,
            value=600
        )

        has_loan = st.selectbox(
            "Has Loan?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        loan_type = st.selectbox(
            "Loan Type",
            ['Gold', 'Personal', 'Home', 'Education', 'Auto', 'Business']
        )

        emi_amount = st.number_input(
            "EMI Amount",
            min_value=0.0,
            max_value=137161.99,
            value=0.0
        )

        kyc_status = st.selectbox(
            "KYC Status",
            ['Verified', 'Pending', 'Expired']
        )

    with col2:
        st.subheader("Transaction Information")

        transaction_type = st.selectbox(
            "Transaction Type",
            ['UPI', 'IMPS', 'NEFT', 'Auto_Debit', 'POS',
             'Cheque', 'RTGS', 'ATM_Withdrawal',
             'Net_Banking', 'Credit_Card']
        )

        transaction_amount = st.number_input(
            "Transaction Amount",
            min_value=2.41,
            max_value=10000000.0,
            value=2035.075
        )

        transaction_direction = st.selectbox(
            "Transaction Direction",
            ['Debit', 'Credit']
        )

        merchant_category = st.selectbox(
            "Merchant Category",
            ['Investment', 'Real Estate', 'Food & Dining',
             'Retail', 'Salary', 'Education', 'Healthcare',
             'E-Commerce', 'Insurance', 'Travel', 'Fuel',
             'Utilities', 'Peer Transfer', 'Entertainment',
             'Government']
        )

        state = st.selectbox(
            "State",
            ['Gujarat', 'Rajasthan', 'Telangana', 'West Bengal',
             'Tamil Nadu', 'Karnataka', 'Delhi', 'UP',
             'Maharashtra', 'Punjab']
        )

        channel = st.selectbox(
            "Transaction Channel",
            ['Mobile_App', 'Web', 'ATM', 'Branch',
             'POS_Terminal', 'API']
        )

        transaction_hour = st.number_input(
            "Transaction Hour",
            min_value=0,
            max_value=23,
            value=11
        )

        transaction_month = st.number_input(
            "Transaction Month",
            min_value=1,
            max_value=12,
            value=7
        )

        transaction_day = st.number_input(
            "Transaction Day",
            min_value=1,
            max_value=31,
            value=16
        )

        transaction_day_of_week = st.number_input(
            "Transaction Day of Week",
            min_value=0,
            max_value=6,
            value=3
        )

    submitted = st.form_submit_button(
        "🔍 Predict Transaction",
        use_container_width=True
    )

# Prediction
if submitted:

    input_data = pd.DataFrame([{
        'account_type': account_type,
        'transaction_type': transaction_type,
        'transaction_amount': transaction_amount,
        'transaction_direction': transaction_direction,
        'account_balance': account_balance,
        'merchant_category': merchant_category,
        'state': state,
        'credit_score': credit_score,
        'has_loan': has_loan,
        'loan_type': loan_type,
        'emi_amount': emi_amount,
        'channel': channel,
        'kyc_status': kyc_status,
        'transaction_hour': transaction_hour,
        'transaction_month': transaction_month,
        'transaction_day': transaction_day,
        'transaction_day_of_week': transaction_day_of_week
    }])

    # Ensure correct feature order
    input_data = input_data[[
        'account_type',
        'transaction_type',
        'transaction_amount',
        'transaction_direction',
        'account_balance',
        'merchant_category',
        'state',
        'credit_score',
        'has_loan',
        'loan_type',
        'emi_amount',
        'channel',
        'kyc_status',
        'transaction_hour',
        'transaction_month',
        'transaction_day',
        'transaction_day_of_week'
    ]]

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.divider()
    st.header("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Fraudulent Transaction Detected")
    else:
        st.success("✅ Non-Fraudulent Transaction")

    st.metric(
        "Predicted Fraud Probability",
        f"{probability * 100:.2f}%"
    )

    st.warning(
        "The model has limited fraud detection performance. "
        "This prediction is for academic demonstration only "
        "and should not be used to make real banking decisions."
    )
