"""Customer Statistics and Grouped Churn Analytics page."""

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.api_client import ApiClientError, ChurnApiClient

st.set_page_config(page_title="Customer Analytics | Churn Platform", layout="wide")
st.header("Customer Statistics & Churn Analytics")

client = ChurnApiClient()

try:
    analytics = client.get_customer_analytics()
except ApiClientError as exc:
    st.error(str(exc))
    st.stop()


def _plot_grouped(data: list[dict], title: str) -> None:
    if not data:
        st.info(f"No data available for {title}.")
        return
    df = pd.DataFrame(data)
    df["churn_pct"] = (df["churn_rate"] * 100).round(2)
    fig = px.bar(
        df,
        x="category",
        y="churn_pct",
        color="churn_pct",
        text="churn_pct",
        title=title,
        labels={"category": "Category", "churn_pct": "Churn Rate (%)"},
        color_continuous_scale="Reds",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    st.plotly_chart(fig, use_container_width=True)


c1, c2 = st.columns(2)
with c1:
    _plot_grouped(analytics["by_contract_type"], "Churn Rate by Contract Type")
    _plot_grouped(analytics["by_payment_method"], "Churn Rate by Payment Method")
with c2:
    _plot_grouped(analytics["by_internet_service"], "Churn Rate by Internet Service")
    _plot_grouped(analytics["by_tenure_bucket"], "Churn Rate by Tenure Bucket")

_plot_grouped(analytics["by_senior_citizen"], "Churn Rate by Senior Citizen Status")

st.divider()
st.subheader("Browse Customers in PostgreSQL")
f1, f2, f3 = st.columns(3)
contract_filter = f1.selectbox(
    "Contract Type", ["All", "Month-to-month", "One year", "Two year"]
)
internet_filter = f2.selectbox("Internet Service", ["All", "DSL", "Fiber optic", "No"])
limit = f3.slider("Rows per page", min_value=10, max_value=200, value=25, step=25)

try:
    customers_resp = client.list_customers(
        limit=limit,
        offset=0,
        contract_type=None if contract_filter == "All" else contract_filter,
        internet_service=None if internet_filter == "All" else internet_filter,
    )
    st.caption(f"Showing {len(customers_resp['items'])} of {customers_resp['pagination']['total']} matching customers")
    st.dataframe(pd.DataFrame(customers_resp["items"]), use_container_width=True, hide_index=True)
except ApiClientError as exc:
    st.error(str(exc))
