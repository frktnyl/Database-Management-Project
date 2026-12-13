"""Model Training, Comparison, Confusion Matrices, and Activation page."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.api_client import ApiClientError, ChurnApiClient

st.set_page_config(page_title="Model Performance | Churn Platform", layout="wide")
st.header("Model Training, Performance & Comparison")

client = ChurnApiClient()

with st.expander("Train Models from PostgreSQL Data", expanded=False):
    algos = st.multiselect(
        "Algorithms",
        options=["logistic_regression", "random_forest"],
        default=["logistic_regression", "random_forest"],
    )
    test_size = st.slider("Test Split Ratio", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
    activate_best = st.checkbox("Automatically activate best model (by F1-score)", value=True)
    if st.button("Start Training", disabled=not algos):
        try:
            with st.spinner("Querying PostgreSQL and training models..."):
                res = client.train_models(algos, test_size=test_size, activate_best=activate_best)
            st.success(
                f"Trained {len(res['trained_models'])} model(s). "
                f"Class distribution: {res['class_distribution']} (imbalance ratio {res['imbalance_ratio']})."
            )
            st.rerun()
        except ApiClientError as exc:
            st.error(str(exc))

try:
    compare = client.compare_models()
except ApiClientError as exc:
    st.error(str(exc))
    st.stop()

models = compare.get("models", [])
if not models:
    st.info("No trained models registered yet. Use the training panel above to train models from PostgreSQL.")
    st.stop()

rows = []
for m in models:
    met = m.get("metrics") or {}
    rows.append(
        {
            "model_id": m["model_id"],
            "Model": f"{m['model_name']} ({m['version']})",
            "Algorithm": m["algorithm"],
            "Active": m["is_active"],
            "Accuracy": float(met.get("accuracy", 0)),
            "Precision": float(met.get("precision_score", 0)),
            "Recall": float(met.get("recall_score", 0)),
            "F1-Score": float(met.get("f1_score", 0)),
            "ROC-AUC": float(met["roc_auc"]) if met.get("roc_auc") is not None else None,
            "Train Rows": m["train_sample_count"],
            "Test Rows": m["test_sample_count"],
        }
    )

df_models = pd.DataFrame(rows)
st.subheader("Model Comparison Table")
st.dataframe(df_models, use_container_width=True, hide_index=True)

melted = df_models.melt(
    id_vars=["Model"],
    value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
    var_name="Metric",
    value_name="Score",
)
fig_compare = px.bar(
    melted,
    x="Metric",
    y="Score",
    color="Model",
    barmode="group",
    title="Classification Metrics Comparison",
    range_y=[0, 1.05],
)
st.plotly_chart(fig_compare, use_container_width=True)

st.subheader("Confusion Matrices & Activation")
cols = st.columns(min(len(models), 2))
for idx, m in enumerate(models[:4]):
    met = m.get("metrics") or {}
    cm = met.get("confusion_matrix") or {}
    if cm:
        z = [[cm.get("tn", 0), cm.get("fp", 0)], [cm.get("fn", 0), cm.get("tp", 0)]]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=z,
                x=["Predicted No", "Predicted Yes"],
                y=["Actual No", "Actual Yes"],
                text=[[str(v) for v in row] for row in z],
                texttemplate="%{text}",
                colorscale="Blues",
            )
        )
        fig_cm.update_layout(
            title=f"{m['model_name']} ({m['version']}) {'[ACTIVE]' if m['is_active'] else ''}"
        )
        with cols[idx % 2]:
            st.plotly_chart(fig_cm, use_container_width=True)
            if not m["is_active"] and st.button(
                f"Activate {m['model_name']} ({m['version']})", key=f"act_{m['model_id']}"
            ):
                try:
                    client.activate_model(m["model_id"])
                    st.rerun()
                except ApiClientError as exc:
                    st.error(str(exc))
