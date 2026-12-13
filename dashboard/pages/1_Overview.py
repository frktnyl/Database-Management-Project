"""Overview, KPIs, Churn Distribution, and Initial CSV Ingestion page."""

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.api_client import ApiClientError, ChurnApiClient

st.set_page_config(page_title="Overview | Churn Platform", layout="wide")
st.header("Platform Overview & Data Ingestion")

client = ChurnApiClient()

try:
    stats = client.get_customer_stats()
    compare = client.compare_models()
    runs = client.list_prediction_runs(limit=10, offset=0)
except ApiClientError as exc:
    st.error(str(exc))
    st.stop()

active_model = next((m for m in compare.get("models", []) if m.get("is_active")), None)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Customers", f"{stats['total_customers']:,}")
col2.metric("Overall Churn Rate", f"{stats['churn_rate'] * 100:.2f}%")
col3.metric(
    "Active Model",
    f"{active_model['model_name']} ({active_model['version']})" if active_model else "None",
)
col4.metric("Prediction Runs", f"{runs['pagination']['total']:,}")

st.divider()

left, right = st.columns(2)
with left:
    st.subheader("Churn Distribution")
    if stats["labeled_customers"] > 0:
        dist_df = pd.DataFrame(
            [
                {"Status": "Retained (No)", "Count": stats["retained_customers"]},
                {"Status": "Churned (Yes)", "Count": stats["churned_customers"]},
            ]
        )
        fig = px.pie(
            dist_df,
            names="Status",
            values="Count",
            hole=0.45,
            color="Status",
            color_discrete_map={"Retained (No)": "#2E86AB", "Churned (Yes)": "#E63946"},
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No labeled customers in PostgreSQL yet. Upload the Kaggle Telco CSV below.")

with right:
    st.subheader("Customer Billing & Tenure Summary")
    summary_df = pd.DataFrame(
        [
            {"Metric": "Labeled Customers", "Value": f"{stats['labeled_customers']:,}"},
            {"Metric": "Avg Tenure (Months)", "Value": f"{stats['avg_tenure_months']:.2f}"},
            {"Metric": "Avg Monthly Charges", "Value": f"${stats['avg_monthly_charges']:.2f}"},
            {"Metric": "Avg Total Charges", "Value": f"${stats['avg_total_charges']:.2f}"},
        ]
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

st.divider()
st.subheader("Initial CSV Dataset Ingestion (One-Time Load into PostgreSQL)")
uploaded = st.file_uploader("Upload Kaggle Telco Customer Churn CSV", type=["csv"])
notes = st.text_input("Batch notes (optional)", value="Kaggle Telco Customer Churn initial load")
if st.button("Ingest CSV into PostgreSQL", disabled=uploaded is None):
    if uploaded is not None:
        try:
            with st.spinner("Validating and ingesting CSV into PostgreSQL..."):
                batch = client.upload_csv(uploaded.getvalue(), uploaded.name, notes or None)
            st.success(
                f"Batch #{batch['batch_id']} ({batch['status']}): "
                f"{batch['inserted_count']} inserted, {batch['skipped_count']} skipped."
            )
            st.rerun()
        except ApiClientError as exc:
            st.error(str(exc))

try:
    batches = client.list_batches(limit=10, offset=0)
    if batches["items"]:
        st.caption("Recent Ingestion Batches")
        st.dataframe(pd.DataFrame(batches["items"]), use_container_width=True, hide_index=True)
except ApiClientError as exc:
    st.warning(str(exc))
