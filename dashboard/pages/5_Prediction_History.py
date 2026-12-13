"""Prediction Runs and Individual Prediction History page."""

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.api_client import ApiClientError, ChurnApiClient

st.set_page_config(page_title="Prediction History | Churn Platform", layout="wide")
st.header("Persisted Prediction History")

client = ChurnApiClient()

try:
    runs_resp = client.list_prediction_runs(limit=50, offset=0)
except ApiClientError as exc:
    st.error(str(exc))
    st.stop()

runs = runs_resp.get("items", [])
if not runs:
    st.info("No prediction runs recorded yet.")
    st.stop()

st.subheader("Prediction Runs")
st.dataframe(pd.DataFrame(runs), use_container_width=True, hide_index=True)

run_ids = [r["run_id"] for r in runs]
selected_run_id = st.selectbox("Inspect Run ID", run_ids)

try:
    detail = client.get_prediction_run_detail(run_id=selected_run_id, limit=500, offset=0)
    preds = detail.get("predictions", [])
    if preds:
        df_preds = pd.DataFrame(preds)
        df_preds["churn_probability"] = df_preds["churn_probability"].astype(float)
        fig = px.histogram(
            df_preds,
            x="churn_probability",
            color="risk_segment",
            nbins=20,
            title=f"Churn Probability Distribution — Run #{selected_run_id}",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(
            df_preds[
                [
                    "prediction_id",
                    "customer_id",
                    "model_id",
                    "predicted_churn",
                    "churn_probability",
                    "risk_segment",
                    "predicted_at",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
except ApiClientError as exc:
    st.error(str(exc))
