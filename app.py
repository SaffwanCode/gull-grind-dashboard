import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import statsmodels.api as sm

# Dashboard configuration
st.set_page_config(
    page_title="Gull & Grind | Sales Analytics",
    page_icon="☕",
    layout="wide"
)

# Load datasets
@st.cache_data
def load_data():
    sales = pd.read_csv(
        "data/gull_grind_daily_sales.csv",
        parse_dates=["date"]
    )

    stores = pd.read_csv(
        "data/gull_grind_stores.csv",
        parse_dates=["opened"]
    )

    calendar = pd.read_csv(
        "data/gull_grind_calendar_2026.csv",
        parse_dates=["date"]
    )

    return sales, stores, calendar


sales, stores, calendar = load_data()

# Dashboard header
st.title("☕ Gull & Grind")
st.subheader("Sales Analytics & Forecasting")
st.caption("Niagara Region • Historical Performance 2022–2025 | Forecast 2026")

st.divider()

# Check that all datasets loaded correctly
col1, col2, col3 = st.columns(3)

col1.metric("Historical Records", f"{len(sales):,}")
col2.metric("Store Locations", len(stores))
col3.metric("Forecast Records", f"{len(calendar):,}")

st.dataframe(sales.head(10), use_container_width=True)