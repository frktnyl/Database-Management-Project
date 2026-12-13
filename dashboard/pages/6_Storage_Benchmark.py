"""3-Way Storage Benchmark (Relational vs. Unindexed JSONB vs. GIN-Indexed JSONB) page."""

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.api_client import ApiClientError, ChurnApiClient

st.set_page_config(page_title="Storage Benchmark | Churn Platform", layout="wide")
st.header("PostgreSQL Storage Benchmark: Relational vs. JSONB")

client = ChurnApiClient()

c1, c2 = st.columns(2)
warmup_runs = c1.number_input("Warm-up Runs (discarded)", min_value=0, max_value=20, value=3)
repetitions = c2.number_input("Timed Repetitions", min_value=1, max_value=100, value=20)

if st.button("Execute 3-Way Storage Benchmark", type="primary"):
    try:
        with st.spinner("Running benchmark against PostgreSQL..."):
            result = client.run_storage_benchmark(
                warmup_runs=int(warmup_runs), repetitions=int(repetitions)
            )
        st.session_state["benchmark_result"] = result
    except ApiClientError as exc:
        st.error(str(exc))

result = st.session_state.get("benchmark_result")
if not result:
    st.info("Click 'Execute 3-Way Storage Benchmark' to measure real PostgreSQL storage footprints and query latencies.")
    st.stop()

st.subheader("Storage Footprint Comparison")
df_foot = pd.DataFrame(result["footprints"])
st.dataframe(df_foot, use_container_width=True, hide_index=True)

fig_foot = px.bar(
    df_foot,
    x="storage_mode",
    y="total_mb",
    color="storage_mode",
    text="total_mb",
    title="Total Relation Size (MB) — Heap + Indexes",
)
st.plotly_chart(fig_foot, use_container_width=True)

st.subheader("Query Latency Comparison (ms)")
df_queries = pd.DataFrame(result["query_results"])
st.dataframe(
    df_queries[
        ["query_name", "storage_mode", "mean_ms", "median_ms", "min_ms", "max_ms", "repetitions"]
    ],
    use_container_width=True,
    hide_index=True,
)

fig_lat = px.bar(
    df_queries,
    x="query_name",
    y="median_ms",
    color="storage_mode",
    barmode="group",
    title="Median Query Execution Time (ms)",
)
st.plotly_chart(fig_lat, use_container_width=True)

with st.expander("EXPLAIN (ANALYZE, BUFFERS) Plans"):
    for item in result["query_results"]:
        st.markdown(f"**{item['query_name']} — `{item['storage_mode']}`**")
        st.json(item["explain_plan"])

st.subheader("Experimental Limitations")
for lim in result.get("limitations", []):
    st.markdown(f"- {lim}")
