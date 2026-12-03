"""Streamlit demo: ask the warehouse a question, see the SQL, the repair trace, the table and a chart.

Run:  streamlit run app.py
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from copilot.agent import CONFIGS, AnalyticsAgent, narrate
from copilot.executor import Executor
from copilot.llm import make_provider

st.set_page_config(page_title="Analytics Copilot", page_icon="📊", layout="wide")


@st.cache_resource
def get_agent(provider_name: str):
    provider = make_provider(provider_name)
    return provider, AnalyticsAgent(provider, Executor(), CONFIGS["full"])


st.title("Analytics Copilot")
st.caption("Ask a business question about the Olist e-commerce warehouse (99K orders, 2016–2018). "
           "The agent writes SQL, checks it is read-only, runs it, repairs its own errors and explains the result.")

with st.sidebar:
    provider_name = st.selectbox("Model", ["ollama", "claude"],
                                 help="ollama = free local Qwen2.5-Coder 7B; claude = Claude Opus 5.5 (needs ANTHROPIC_API_KEY)")
    st.markdown("**Try:**")
    examples = [
        "Which 5 states have the highest GMV?",
        "How did monthly orders grow during 2018?",
        "Do late deliveries get worse reviews?",
        "Which categories have the highest freight per item?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state["q"] = ex

question = st.text_input("Question", value=st.session_state.get("q", ""), placeholder="e.g. What is the average order value by payment type?")
if question:
    provider, agent = get_agent(provider_name)
    with st.spinner("Thinking, writing SQL, running it..."):
        run = agent.ask(question)
        answer = narrate(provider, run)
    st.subheader("Answer")
    st.write(answer)

    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown(f"**SQL** ({len(run.attempts)} attempt{'s' if len(run.attempts) > 1 else ''}, {run.seconds:.1f}s)")
        st.code(run.sql or "", language="sql", wrap_lines=True)
        if len(run.attempts) > 1:
            with st.expander("Self-repair trace"):
                for i, a in enumerate(run.attempts, 1):
                    st.markdown(f"**Attempt {i}**" + (f" — error: `{a.error}`" if a.error else " — ok"))
                    st.code(a.sql, language="sql", wrap_lines=True)
    if run.ok:
        df = pd.DataFrame(run.result.rows, columns=run.result.columns)
        with col2:
            st.markdown(f"**Result** ({len(df)} rows)")
            st.dataframe(df, use_container_width=True, hide_index=True)
        # simple chart heuristics: date/category column + one numeric column
        num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        dims = [c for c in df.columns if c not in num]
        if len(df) > 1 and num and dims:
            x = dims[0]
            chart_df = df.set_index(x)[num[:1]]
            if isinstance(df[x].iloc[0], (dt.date, dt.datetime)):
                st.line_chart(chart_df)
            else:
                st.bar_chart(chart_df)
