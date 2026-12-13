"""Streamlit entrypoint for the Customer Churn Prediction & Analytics Platform."""

import streamlit as st

from dashboard.api_client import ApiClientError, ChurnApiClient

st.set_page_config(
    page_title="Customer Churn Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Customer Churn Prediction & Analytics Platform")
st.markdown(
    """
    Welcome to the **PostgreSQL + Machine Learning** Customer Churn Platform.

    **Mandatory Data Flow:**
    `PostgreSQL → SQL Queries → Preprocessing → Logistic Regression / Random Forest → Predictions → PostgreSQL → FastAPI → Streamlit`

    Use the navigation sidebar to explore:
    1. **Overview & Ingestion**: Dataset KPIs, churn distribution, and one-time CSV ingestion.
    2. **Customer Analytics**: Grouped churn rates across contracts, services, tenure, and billing.
    3. **Model Performance**: Train, evaluate, and compare Logistic Regression vs. Random Forest.
    4. **Churn Prediction**: Individual "what-if" / customer-ID scoring and SQL-filtered batch scoring.
    5. **Prediction History**: Audit persisted prediction runs and individual risk segments.
    6. **Storage Benchmark**: 3-way comparison of Normalized Relational vs. Unindexed JSONB vs. GIN-Indexed JSONB.
    """
)

client = ChurnApiClient()
with st.sidebar:
    st.subheader("Backend Status")
    try:
        health = client.health()
        st.success(f"API: {health['status']} | DB: {health['database']}")
    except ApiClientError as exc:
        st.error(str(exc))
