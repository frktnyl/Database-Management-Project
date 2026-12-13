"""Individual and Batch Churn Prediction page."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.api_client import ApiClientError, ChurnApiClient

st.set_page_config(page_title="Churn Prediction | Churn Platform", layout="wide")
st.header("Customer Churn Prediction")

client = ChurnApiClient()

try:
    models_resp = client.list_models(limit=50, offset=0)
    model_options = {
        f"#{m['model_id']} - {m['model_name']} ({m['version']}) {'[ACTIVE]' if m['is_active'] else ''}": m["model_id"]
        for m in models_resp.get("items", [])
    }
except ApiClientError as exc:
    st.error(str(exc))
    st.stop()

if not model_options:
    st.warning("No trained models available. Train a model on the Model Performance page first.")
    st.stop()

tab_single, tab_batch = st.tabs(["Individual Prediction", "Batch Prediction"])

with tab_single:
    mode = st.radio("Prediction Input Mode", ["Existing Customer ID", "Custom Customer Features"], horizontal=True)
    selected_label = st.selectbox("Model", list(model_options.keys()), key="single_model")
    threshold = st.slider("Decision Threshold", 0.1, 0.9, 0.5, 0.05, key="single_thresh")

    payload: dict = {
        "model_id": model_options[selected_label],
        "decision_threshold": threshold,
    }

    if mode == "Existing Customer ID":
        customer_id = st.number_input("PostgreSQL Customer ID", min_value=1, value=1, step=1)
        payload["customer_id"] = int(customer_id)
    else:
        c1, c2, c3 = st.columns(3)
        gender = c1.selectbox("Gender", ["Female", "Male"])
        senior = c1.checkbox("Senior Citizen", value=False)
        partner = c1.checkbox("Partner", value=False)
        dependents = c1.checkbox("Dependents", value=False)
        tenure = c1.number_input("Tenure (Months)", min_value=0, value=6, step=1)
        phone = c1.checkbox("Phone Service", value=True)
        multiple_lines = c2.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet = c2.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        online_sec = c2.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_bkp = c2.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_prot = c2.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_sup = c2.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        stream_tv = c3.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        stream_mov = c3.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
        contract = c3.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        paperless = c3.checkbox("Paperless Billing", value=True)
        payment = c3.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly = c3.number_input("Monthly Charges ($)", min_value=0.0, value=75.0, step=1.0)
        total = c3.number_input("Total Charges ($)", min_value=0.0, value=450.0, step=10.0)
        payload["features"] = {
            "gender": gender,
            "senior_citizen": senior,
            "partner": partner,
            "dependents": dependents,
            "tenure_months": int(tenure),
            "phone_service": phone,
            "multiple_lines": multiple_lines,
            "internet_service": internet,
            "online_security": online_sec,
            "online_backup": online_bkp,
            "device_protection": device_prot,
            "tech_support": tech_sup,
            "streaming_tv": stream_tv,
            "streaming_movies": stream_mov,
            "contract_type": contract,
            "paperless_billing": paperless,
            "payment_method": payment,
            "monthly_charges": float(monthly),
            "total_charges": float(total),
        }

    if st.button("Predict Churn", type="primary"):
        try:
            res = client.predict_single(payload)
            pred = res["prediction"]
            prob = float(pred["churn_probability"])
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={"suffix": "%"},
                    title={"text": f"Churn Probability ({pred['risk_segment'].upper()} RISK)"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "steps": [
                            {"range": [0, 35], "color": "#D4EDDA"},
                            {"range": [35, 65], "color": "#FFF3CD"},
                            {"range": [65, 100], "color": "#F8D7DA"},
                        ],
                    },
                )
            )
            st.plotly_chart(fig_gauge, use_container_width=True)
            st.success(
                f"Persisted in Run #{res['run']['run_id']} | "
                f"Predicted Churn: {pred['predicted_churn']} | "
                f"Probability: {prob:.2%} | Risk: {pred['risk_segment']}"
            )
        except ApiClientError as exc:
            st.error(str(exc))

with tab_batch:
    b_model = st.selectbox("Model", list(model_options.keys()), key="batch_model")
    b1, b2, b3, b4 = st.columns(4)
    b_contract = b1.selectbox("Contract Filter", ["All", "Month-to-month", "One year", "Two year"])
    b_internet = b2.selectbox("Internet Filter", ["All", "DSL", "Fiber optic", "No"])
    b_limit = b3.number_input("Max Customers", min_value=1, max_value=10000, value=200, step=50)
    b_thresh = b4.slider("Threshold", 0.1, 0.9, 0.5, 0.05, key="batch_thresh")
    only_unlabeled = st.checkbox("Only unlabeled customers", value=False)

    if st.button("Run Batch Prediction", type="primary"):
        try:
            with st.spinner("Scoring customers from PostgreSQL..."):
                batch_res = client.predict_batch(
                    {
                        "model_id": model_options[b_model],
                        "decision_threshold": b_thresh,
                        "contract_type": None if b_contract == "All" else b_contract,
                        "internet_service": None if b_internet == "All" else b_internet,
                        "only_unlabeled": only_unlabeled,
                        "limit": int(b_limit),
                    }
                )
            run = batch_res["run"]
            preds = batch_res["predictions"]
            st.success(
                f"Batch Run #{run['run_id']} complete: "
                f"{run['churn_predicted_count']} / {run['total_records']} predicted to churn."
            )
            df_preds = pd.DataFrame(preds)
            fig_risk = px.histogram(
                df_preds, x="risk_segment", color="risk_segment", title="Risk Segment Breakdown"
            )
            st.plotly_chart(fig_risk, use_container_width=True)
            st.dataframe(
                df_preds[
                    ["prediction_id", "customer_id", "predicted_churn", "churn_probability", "risk_segment"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        except ApiClientError as exc:
            st.error(str(exc))
